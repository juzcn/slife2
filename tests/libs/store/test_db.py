"""The turn store, on its own.

Every other test reaches the store through two MCP hops and a scripted model, so
what they can assert is what survives the trip.  These are about the store
itself: the shape of the table, what a saved turn reads back as, and the two
rules that live on the save path rather than in any caller — an image becomes a
note, and a damaged row does not take the rest of the history with it.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime

import pytest

from slife2.helpers.clock import at, now
from slife2.helpers.fs import WINDOWS_RESERVED_NAMES
from slife2.helpers.timeutil import InvalidTimeBound
from slife2.libs.host.paths import DATA_ENV_VAR, agent_dir
from slife2.libs.store import index
from slife2.libs.store.catalogue import ToolStore
from slife2.libs.store.db import (
    _TURN_COLUMNS,
    MAX_AGENT_NAME,
    MissingTurns,
    StaleSchema,
    TurnStore,
    UnreadableTurns,
    message_text,
    safe_agent_name,
    store_for,
    strip_images,
)
from slife2.libs.store.index import _rowid
from slife2.libs.turn import attachments
from slife2.libs.turn.messages import Usage
from tests.fakes import StubEmbedder

pytestmark = pytest.mark.unit

#: Saving a turn now embeds it, and these tests are about what the store does
#: with a turn rather than about the model that produced the vector — so they
#: all save through the same stub.  It is deterministic, which is what lets a
#: semantic assertion mean something; see `tests.fakes.StubEmbedder`.
EMBEDDER = StubEmbedder()


def test_the_table_is_the_agreed_schema(tmp_path) -> None:
    """The columns are the contract — including the ones nothing writes yet.

    Adding a table later is what `CREATE TABLE IF NOT EXISTS` is for; adding a
    *column* to a table that already has rows is the thing this module has no
    mechanism for, which is why an older file is reported rather than altered
    (`test_a_file_from_before_the_usage_breakdown_is_reported`).  So `summary`
    and `tags` existed empty before the feature that fills them, and `usage`
    joins them for the same reason: the shape is decided here, once.

    There is no `user_message` column.  The user's half does not sit beside the
    assistant's; the turn is one list and the user's message is its first
    element, so a column for it would be a second copy.
    """
    store = TurnStore(tmp_path / "jack.turn.db")
    with sqlite3.connect(store.path) as connection:
        columns = [row[1] for row in connection.execute("PRAGMA table_info(turn)")]

    assert columns == [
        "messages",
        "summary",
        "tags",
        "created_at",
        "completed_at",
        "channel",
        "who_helped",
        "what_model",
        "token_count",
        "context_tokens",
        "usage",
    ]
    # And the check an old file is held to is this same list, so a column added
    # to `_SCHEMA` without `_TURN_COLUMNS` (or the other way round) fails here
    # rather than as a missing column nobody declared.
    assert frozenset(columns) == _TURN_COLUMNS


@pytest.mark.asyncio
async def test_a_saved_turn_reads_back_whole(tmp_path) -> None:
    """Every value that went in comes out, unmangled."""
    store = TurnStore(tmp_path / "jack.turn.db")
    messages = [
        {"role": "user", "content": "what is 2+2?"},
        {"role": "assistant", "content": "It is 42."},
    ]

    usage = Usage(
        prompt_tokens=200, completion_tokens=45, cache_read=150, cache_creation=20
    )
    turn_id = await store.save_turn(
        embedder=EMBEDDER,
        messages=messages,
        channel="tui",
        who_helped="jack",
        what_model="deepseek/deepseek-flash",
        token_count=usage.total_tokens,
        context_tokens=135,
        usage=usage,
        created_at="2026-10-07T08:00:00+08:00",
        completed_at="2026-10-07T08:00:02+08:00",
    )

    assert turn_id == 1
    assert store.count() == 1
    (record,), _ = store.turns()
    assert record.turn_id == turn_id
    assert record.messages == messages
    assert record.channel == "tui"
    assert record.who_helped == "jack"
    assert record.what_model == "deepseek/deepseek-flash"
    # The bill for the turn and the size it had grown to are different numbers,
    # which is the whole reason there are two columns.
    assert (record.token_count, record.context_tokens) == (245, 135)
    # And the bill's split came back whole, cache fields included: a ratio
    # cannot be reconstructed from the total.
    assert record.usage == usage
    assert record.to_wire()["usage"] == usage.to_wire()
    assert record.created_at == "2026-10-07T08:00:00+08:00"
    assert record.completed_at == "2026-10-07T08:00:02+08:00"
    assert (record.summary, record.tags) == ("", "")


@pytest.mark.asyncio
async def test_a_usage_object_that_parses_but_is_foreign_drops_the_split(
    tmp_path, caplog
) -> None:
    """**A parseable foreign object is not an all-zero split.**  `Usage.from_wire`
    coerces every missing key to zero, so a stored `{"prompt": 10}` would read
    as an honest "no cache" measurement nobody made.  The shape is checked
    against the writer's keys; the totals stay, the split goes, the row is named.
    """
    path = tmp_path / "jack.turn.db"
    store = TurnStore(path)
    usage = Usage(
        prompt_tokens=200, completion_tokens=45, cache_read=150, cache_creation=20
    )
    await store.save_turn(
        embedder=EMBEDDER,
        messages=[{"role": "user", "content": "hi"}],
        channel="tui",
        who_helped="jack",
        what_model="deepseek/deepseek-flash",
        token_count=usage.total_tokens,
        context_tokens=135,
        usage=usage,
        created_at="2026-10-07T08:00:00+08:00",
        completed_at="2026-10-07T08:00:02+08:00",
    )
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE turn SET usage = ?", ('{"prompt": 10}',))

    with caplog.at_level(logging.WARNING, logger="slife2.libs.store.db"):
        (record,), _ = store.turns()

    assert record.usage is None
    assert record.token_count == usage.total_tokens
    assert "not this build's breakdown" in caplog.text


@pytest.mark.asyncio
async def test_turns_are_newest_first(tmp_path) -> None:
    """Retrieval is by time, and the order is the rowid's — not the clock's.

    Two turns written in the same second are the common case, so a tie has to
    break on something monotonic rather than on a timestamp that cannot.
    """
    store = TurnStore(tmp_path / "jack.turn.db")
    for text in ("first", "second", "third"):
        await store.save_turn(
            embedder=EMBEDDER, messages=[{"role": "user", "content": text}]
        )

    records, total = store.turns()
    assert [r.messages[0]["content"] for r in records] == [
        "third",
        "second",
        "first",
    ]
    assert total == 3

    records, _ = store.turns(limit=2)
    assert [r.messages[0]["content"] for r in records] == ["third", "second"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "damage",
    [
        # Will not parse, which is the half this tolerance always covered.
        "not json",
        # Parses, and is not a list of messages: a string, a number, a list of
        # things that have no keys.
        '"hello"',
        "5",
        "[1, 2]",
        "null",
        # Parses into a list of mappings, and a mapping's own fields are the
        # shape too: `Message.from_wire` iterates `tool_calls` and asks each
        # entry for `function`, so these raised an `AttributeError` out of the
        # runtime's restore and lost the whole conversation.
        '[{"role": "assistant", "content": "hi", "tool_calls": "oops"}]',
        '[{"role": "assistant", "content": "hi", "tool_calls": [1]}]',
        '[{"role": "assistant", "content": "hi", "tool_calls": [{"function": "x"}]}]',
    ],
)
async def test_a_damaged_row_does_not_hide_the_others(tmp_path, caplog, damage) -> None:
    """One unreadable turn is one turn, not a history that cannot be read.

    Refusing to return anything because one row's JSON is half-written turns a
    small problem into a total one, and the rows either side of it are fine.

    **"Unreadable" is the shape as well as the parse.**  `'"hello"'` parses, so
    it used to be handed on as `messages` — and every reader of a turn asks the
    list for keys, so `to_listing` here, and `index_status` and `sync_indexes`
    below, died of `'str' object has no attribute 'get'` inside a comprehension.
    That is not one damaged turn: it is the whole history, plus the whole
    `slife2-context` plugin, which lists and indexes every turn file as it comes
    up — strictly worse than the total loss the tolerance exists to prevent.
    The row is the one the sync would embed as well (`turn_chunk` deleted), so
    both paths that read a stored turn are asked here.

    The warning is asserted because it is the only trace a damaged row leaves:
    a line that does not say *which* row leaves an operator counting rows by
    hand.
    """
    path = tmp_path / "jack.turn.db"
    store = TurnStore(path)
    await store.save_turn(embedder=EMBEDDER, messages=[{"role": "assistant", "c": 1}])
    await store.save_turn(embedder=EMBEDDER, messages=[{"role": "assistant", "c": 2}])

    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE turn SET messages = ? WHERE rowid = 1", (damage,))
        # Nothing else about the row is damaged, so it is the sync's to find.
        connection.execute("DELETE FROM turn_chunk WHERE turn_id = 1")

    with caplog.at_level(logging.WARNING, logger="slife2.libs.store.db"):
        records, _ = store.turns()
        listing = records[1].to_listing()
        status = store.index_status(EMBEDDER)
        await store.sync_indexes(EMBEDDER)

    assert [r.messages for r in records] == [[{"role": "assistant", "c": 2}], []]
    assert records[1].messages == []
    assert records[1].body_unreadable is True, "damage is not an empty turn"
    assert records[0].body_unreadable is False
    assert listing["user_message"] == "" and listing["turn_id"] == 1
    assert listing["unreadable"] is True
    # A row with no readable text owes no vector — the same state a turn that
    # held nothing to embed is in — so the file is indexed, and the plugin that
    # refuses to serve an unready one still comes up.
    assert status["ready"] is True, status["problems"]
    assert "turn 1's messages" in caplog.text


@pytest.mark.asyncio
async def test_a_summary_over_a_damaged_row_is_still_written(tmp_path) -> None:
    """`update_summary` reads the row the way every other reader does.

    It used to parse `messages` itself, so the tolerance the rest of the store
    applies to a damaged row stopped at the one writer: annotating the turn
    raised out of the tool instead of writing the summary beside the damage.
    """
    path = tmp_path / "jack.turn.db"
    store = TurnStore(path)
    await store.save_turn(
        embedder=EMBEDDER, messages=[{"role": "user", "content": "hi"}]
    )
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE turn SET messages = ? WHERE rowid = 1", ("[1, 2]",))

    assert store.update_summary(1, summary="a note", tags="filed") is True
    (record,), _ = store.turns()
    assert (record.summary, record.tags) == ("a note", "filed")


@pytest.mark.asyncio
async def test_a_summary_update_takes_the_write_lock_before_it_reads(
    tmp_path, monkeypatch
) -> None:
    """The read and the write are one transaction, not a read then a write.

    `update_summary` writes both columns, so a second caller's tag update that
    lands between this call's SELECT and its UPDATE is erased when this call
    writes the summary and tag it read before that commit — the lost update a
    read-modify-write without a write lock always has.  `BEGIN IMMEDIATE` is
    what makes the SELECT part of the write; the first statement on the
    connection is the assertion.
    """
    path = tmp_path / "jack.turn.db"
    store = TurnStore(path)
    await store.save_turn(
        embedder=EMBEDDER, messages=[{"role": "user", "content": "hi"}]
    )

    statements: list[str] = []
    original = index.connect_to

    def traced(target):
        connection = original(target)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(index, "connect_to", traced)
    assert store.update_summary(1, tags="planning") is True

    assert statements[0].strip().upper() == "BEGIN IMMEDIATE", statements


@pytest.mark.asyncio
async def test_the_live_context_is_kind_stamped_and_round_trips(tmp_path) -> None:
    """The stored state is `(kind, JSON state)`; the store keeps it opaque."""
    store = TurnStore(tmp_path / "jack.turn.db")
    assert store.context() is None, "a fresh file has no live context recorded"
    stored = store.set_context("dual_granularity", {"turn_ids": [3, 1]})
    assert (stored.kind, stored.state) == ("dual_granularity", {"turn_ids": [3, 1]})
    assert store.context() == stored
    assert store.context().state["turn_ids"] == [3, 1], "the order is kept"


@pytest.mark.asyncio
async def test_a_saved_turn_advances_the_live_state_in_the_save(tmp_path) -> None:
    """The on-save hook runs inside the save's transaction with the turn id."""
    path = tmp_path / "jack.turn.db"
    store = TurnStore(path)
    seen: list[tuple[object, int, list[dict]]] = []

    def extend(payload, turn_id, messages):
        seen.append((payload, turn_id, messages))
        base = list((payload or {}).get("turn_ids", []))
        return {"turn_ids": [*base, turn_id]}

    from slife2.libs.store.db import LiveAppend

    live = LiveAppend(kind="dual_granularity", extend=extend)
    first = await store.save_turn(
        messages=[{"role": "user", "content": "hi"}],
        embedder=EMBEDDER,
        live=live,
    )
    second = await store.save_turn(
        messages=[{"role": "user", "content": "again"}],
        embedder=EMBEDDER,
        live=live,
    )
    assert store.context().kind == "dual_granularity"
    assert store.context().state == {"turn_ids": [first, second]}
    assert seen[0][0] is None, "a fresh conversation's first save builds the state"
    assert seen[1][0] == {"turn_ids": [first]}, "the next save extends it"
    assert seen[0][1] == first
    assert seen[1][2] == [{"role": "user", "content": "again"}]


@pytest.mark.asyncio
async def test_a_save_under_another_kind_is_refused(tmp_path) -> None:
    """A conversation cannot silently move from one kind's state to another's."""
    from slife2.libs.store.db import LiveAppend

    path = tmp_path / "jack.turn.db"
    store = TurnStore(path)
    store.set_context("message_granularity", {"kept": ["1.0"]})
    live = LiveAppend(kind="dual_granularity", extend=lambda _s, _t, _m: {"turn_ids": []})
    with pytest.raises(ValueError, match="message_granularity") as raised:
        await store.save_turn(
            messages=[{"role": "user", "content": "hi"}],
            embedder=EMBEDDER,
            live=live,
        )
    assert "dual_granularity" in str(raised.value)
    assert "delete the turn store" in str(raised.value)
    assert store.context().kind == "message_granularity", "nothing was written"
    assert store.count() == 0, "the refused save stored no turn"


@pytest.mark.asyncio
async def test_a_save_without_a_live_hook_leaves_the_context_untouched(tmp_path) -> None:
    """A direct store write with no kind hook records no live context."""
    store = TurnStore(tmp_path / "jack.turn.db")
    await store.save_turn(
        messages=[{"role": "user", "content": "hi"}], embedder=EMBEDDER
    )
    assert store.context() is None


def test_a_file_with_the_old_context_table_is_refused(tmp_path) -> None:
    """A `context(turn_ids)` file predates the kind-stamped state: no migration."""
    path = tmp_path / "jack.turn.db"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE context (id INTEGER PRIMARY KEY CHECK (id = 1),"
            " turn_ids TEXT NOT NULL DEFAULT '[]')"
        )
    with pytest.raises(StaleSchema, match="context"):
        TurnStore(path)


def test_a_damaged_context_state_is_refused_not_read_as_absent(tmp_path) -> None:
    """A state that is not JSON is damage, not an unrecorded context."""
    path = tmp_path / "jack.turn.db"
    store = TurnStore(path)
    with sqlite3.connect(path) as connection:
        connection.execute(
            "INSERT INTO context (id, kind, state) VALUES (1, 'dual_granularity', 'not json')"
        )
    with pytest.raises(ValueError, match="context.state"):
        store.context()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "damaged",
    [
        # `bool` is an `int`, so this coerces to turn 1.
        "[true]",
        # A mapping iterates its keys, so this coerces to turn 5.
        '{"5": true}',
        # A float truncates to a plausible id.
        "[1.5]",
        # A numeric string is not what this column's writer writes.
        '["7"]',
    ],
)
async def test_a_damaged_live_state_is_refused_rather_than_coerced(
    tmp_path, damaged
) -> None:
    """A parsed value is not yet a list of turn ids.

    `normalise_ids` coerces whatever it is handed, and the coercions that
    produce a *plausible* id are the dangerous ones: `[true]` becomes `[1]` and
    `{"5": true}` becomes `[5]`, so a damaged list silently adds a turn nobody
    named to the live conversation — and the next save writes it back, making
    the wrong id permanent.  The kind's codec refuses anything that is not a
    list of whole ints.
    """
    from slife2.libs.live_context.kinds.dual_granularity import DUAL_GRANULARITY
    from slife2.libs.live_context.registry import kind_runtime

    path = tmp_path / "jack.turn.db"
    store = TurnStore(path)
    store.set_context("dual_granularity", {"turn_ids": json.loads(damaged)})

    with pytest.raises(ValueError, match="turn ids"):
        kind_runtime(DUAL_GRANULARITY).decode_state(store.context().state)


@pytest.mark.asyncio
async def test_a_live_context_id_no_row_can_have_is_dropped(tmp_path) -> None:
    """An integer past SQLite's range is not a turn id, and it used to raise.

    No row can hold the id, so it is the registered drop-and-count case — and
    dropping it in the decoder keeps the next save from writing it back.
    """
    from slife2.libs.live_context.kinds.dual_granularity import DUAL_GRANULARITY
    from slife2.libs.live_context.registry import kind_runtime

    path = tmp_path / "jack.turn.db"
    store = TurnStore(path)
    await _turn(store, "the question", "the answer", at=now())
    store.set_context(
        "dual_granularity", {"turn_ids": [1, 9223372036854775808]}
    )

    runtime = kind_runtime(DUAL_GRANULARITY)
    assert runtime.decode_state(store.context().state).turn_ids == [1]
    assert [record.turn_id for record in store.turns_by_ids([1])] == [1]


@pytest.mark.asyncio
async def test_a_missing_live_context_row_is_reported_not_dropped(tmp_path) -> None:
    """**A name with no row is damage, not a shorter conversation.**

    The live-context list says which turns the conversation is made of.  A list
    naming a row the file no longer has means the file was pruned or rebuilt
    underneath; a restore that dropped it would come back shorter and call that
    a decision.  `fetch_turns` gives the caller both halves; `turns_by_ids`
    refuses the missing one with the ids and the repair.
    """
    store = TurnStore(tmp_path / "jack.turn.db")
    await _turn(store, "the question", "the answer", at=now())

    records, missing = store.fetch_turns([1, 404])
    assert [record.turn_id for record in records] == [1]
    assert missing == [404]

    with pytest.raises(MissingTurns) as raised:
        store.turns_by_ids([1, 404])
    assert raised.value.ids == [404]
    assert "404" in str(raised.value) and "repair" in str(raised.value)


@pytest.mark.asyncio
async def test_an_unreadable_live_context_row_is_not_read_as_empty(tmp_path) -> None:
    """The strict reader refuses a damaged body; the browse carries the flag."""
    path = tmp_path / "jack.turn.db"
    store = TurnStore(path)
    await _turn(store, "the question", "the answer", at=now())
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE turn SET messages = ? WHERE rowid = 1", ('"not messages"',)
        )

    (record,), _ = store.turns()
    assert record.body_unreadable is True
    with pytest.raises(UnreadableTurns) as raised:
        store.turns_by_ids([1])
    assert raised.value.ids == [1]
    assert "cannot be read" in str(raised.value)


@pytest.mark.asyncio
async def test_a_summary_that_cannot_be_encoded_does_not_lose_the_turn(
    tmp_path,
) -> None:
    """The text columns are `storable` too, not only the message body.

    A summary and tags come from the same model answer the messages do, so a
    lone surrogate in one must take the same U+FFFD the body does rather than
    failing the insert and losing the whole turn.  The name and stamp columns
    are no exception: `who_helped` is an agent name, which arrives from a
    command line with anything in it, and `channel`/`what_model` are text the
    same way — a surrogate in one used to raise `UnicodeEncodeError` at the
    INSERT and lose the turn the comment promised it never would.
    """
    store = TurnStore(tmp_path / "jack.turn.db")

    turn_id = await store.save_turn(
        embedder=EMBEDDER,
        messages=[{"role": "user", "content": "hi"}],
        summary="half a character: \ud83d",
        tags="tag\ud83d",
        channel="chan\ud83d",
        who_helped="ja\ud83dck",
        what_model="local/b\ud83dig",
    )

    assert turn_id == 1
    (record,), _ = store.turns()
    assert record.summary == "half a character: �"
    assert record.tags == "tag�"
    assert record.channel == "chan�"
    assert record.who_helped == "ja�ck"
    assert record.what_model == "local/b�ig"
    assert store.update_summary(1, summary="again \ud83d") is True
    (record,), _ = store.turns()
    assert record.summary == "again �"


def test_an_insert_that_recorded_nothing_is_not_a_rowid_of_zero() -> None:
    """**`lastrowid or 0` is a wrong fact, not a default.**

    A rowid is what names a row to the keyword index, the vector index and the
    live-context list, so an INSERT that recorded nothing used to leave all
    three agreeing on `0` — a turn nothing could ever find, in an index that
    counted as complete.  `lastrowid` is `None` only when the statement inserted
    nothing, and that is a fault to name rather than a case to carry on from.
    """

    class Nothing:
        lastrowid = None

    with pytest.raises(RuntimeError) as raised:
        _rowid(Nothing(), what="a turn")
    assert "a turn" in str(raised.value)


def test_a_file_from_the_previous_schema_is_refused(tmp_path, caplog) -> None:
    """**An old file is refused, not rebuilt beside itself.**

    Creating an empty `turn` table in it would leave the old rows on disk and
    every read afterwards reporting no history — turns invisible while nothing
    looks wrong, which the store's own comment calls worse than turns that are
    gone.  There is no migration layer, and the file is not this build's to
    half-use.  Reported once per process per file; refused every time.
    """
    path = tmp_path / "jack.turn.db"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE turns (id INTEGER PRIMARY KEY, prompt TEXT)")
        connection.execute("INSERT INTO turns (prompt) VALUES ('from before')")

    with caplog.at_level(logging.ERROR, logger="slife2.libs.store.db"):
        with pytest.raises(StaleSchema) as refusal:
            TurnStore(path)
        with pytest.raises(StaleSchema):
            TurnStore(path)

    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1, errors
    assert str(path) in str(refusal.value)
    # The refusal runs before the DDL, so the old file is exactly as it was.
    with sqlite3.connect(path) as connection:
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    assert tables == {"turns"}


def test_a_file_from_before_the_usage_breakdown_is_refused(tmp_path, caplog) -> None:
    """A column is the one addition `CREATE TABLE IF NOT EXISTS` cannot make.

    The `turn` table is already there, so the only thing that could add `usage`
    is an `ALTER` — the migration this module does not have.  **Refused, not
    merely reported**: serving the file used to fail later, per row, as
    `IndexError: No item with that key` from `_row_to_record` — the message a
    restarted window showed, naming neither the file nor the remedy.

    Every column this build declares is checked, not `usage` by name, so the
    next addition is the same case rather than a second check.
    """
    path = tmp_path / "jack.turn.db"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE turn ("
            " messages TEXT NOT NULL DEFAULT '[]',"
            " created_at TEXT NOT NULL,"
            " token_count INTEGER NOT NULL DEFAULT 0,"
            " context_tokens INTEGER NOT NULL DEFAULT 0)"
        )

    with caplog.at_level(logging.ERROR, logger="slife2.libs.store.db"):
        with pytest.raises(StaleSchema) as refusal:
            TurnStore(path)
        with pytest.raises(StaleSchema):
            TurnStore(path)

    message = str(refusal.value)
    assert str(path) in message
    # `usage` is the column that arrived last; `summary` did not, and the
    # refusal names it all the same.
    assert "usage" in message and "summary" in message

    # Reported once per process per file — the store is built on every call.
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1, errors


def test_a_refused_file_is_left_as_it_was_found(tmp_path) -> None:
    """The check runs before the DDL, so a file that is refused is not written.

    `executescript` would otherwise add the tables this build owns — `context`,
    the indexes — to a file it then refuses to serve; the schema of a file
    nobody can use is not this store's to extend while nobody is looking.
    """
    path = tmp_path / "jack.turn.db"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE turn (messages TEXT NOT NULL DEFAULT '[]')")

    with pytest.raises(StaleSchema):
        TurnStore(path)

    with sqlite3.connect(path) as connection:
        tables = {
            str(row[0])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    assert tables == {"turn"}


@pytest.mark.asyncio
async def test_surrogates_are_normalised_rather_than_losing_the_turn(tmp_path) -> None:
    """Text SQLite cannot encode must not cost the whole record.

    Not exotic input: a provider's token stream is JSON, and CPython's `json`
    leaves `\\uXXXX` pairs uncombined — so an emoji arrives as *two* surrogate
    characters, and an ordinary answer containing one would fail to bind and
    take the whole turn with it.  The pair is a character and wants putting back
    together; a lone surrogate is not one and becomes U+FFFD.
    """
    store = TurnStore(tmp_path / "jack.turn.db")
    emoji_as_escaped = json.loads('"\\ud83d\\ude00"')

    turn_id = await store.save_turn(
        embedder=EMBEDDER,
        messages=[
            {"role": "user", "content": "an emoji: " + emoji_as_escaped},
            {"role": "assistant", "content": "half a character: \ud800"},
        ],
    )

    assert turn_id == 1
    (record,), _ = store.turns()
    assert record.messages == [
        {"role": "user", "content": "an emoji: \U0001f600"},
        {"role": "assistant", "content": "half a character: �"},
    ]


@pytest.mark.asyncio
async def test_agents_are_isolated_by_file(tmp_path, monkeypatch) -> None:
    """Written to that agent's database, and reachable from no other.

    Isolation is a property of the filesystem here, not a `WHERE` clause, so
    there is no query that could forget to filter.
    """
    monkeypatch.setenv(DATA_ENV_VAR, str(tmp_path))
    jack, jill = store_for("jack"), store_for("jill")

    await jack.save_turn(
        embedder=EMBEDDER, messages=[{"role": "user", "content": "mine"}]
    )

    assert jack.path != jill.path
    assert jack.count() == 1
    assert jill.count() == 0


@pytest.mark.asyncio
async def test_a_subagents_store_is_its_own_directory(tmp_path, monkeypatch) -> None:
    """One directory in, under the agent that made it, and nobody else's.

    The nesting is what makes a subagent removable in one operation: everything
    it writes is underneath `agents/<agent>/subagents/<subagent>/`, so removing it
    is removing a directory rather than a list of files somebody has to keep
    complete.  And it is *its own* conversation — a subagent that shared its
    parent's file would be a second writer on the one thing the layout keeps
    apart.
    """
    monkeypatch.setenv(DATA_ENV_VAR, str(tmp_path))
    jack = store_for("jack")
    researcher = store_for("jack", "researcher")

    await researcher.save_turn(
        embedder=EMBEDDER, messages=[{"role": "user", "content": "mine"}]
    )

    assert researcher.path == agent_dir("jack", "researcher") / "turns.db"
    assert researcher.path != jack.path
    assert researcher.count() == 1
    assert jack.count() == 0


@pytest.mark.asyncio
async def test_an_oversized_tool_result_is_kept_whole(tmp_path) -> None:
    """**The record keeps what happened, and the second rule is gone.**

    A result over a size was saved as a head-and-tail digest, on the argument
    that tool output is reproducible — re-run the tool and the answer comes
    back.  Two things were wrong with that, and the second is the one that
    decided it: nothing checked the argument (a `git status` after a commit
    answers differently the second time), and *which* part of an output matters
    is the tool designer's judgement rather than the store's.

    What a model is shown is bounded where text enters a context — the harness
    truncates a result, and the cabinet's `dump_read`/`dump_grep` read back
    what it was cut from.  Bounding it here as well would be a second rule
    about the same thing, and one the model cannot read past.
    """
    store = TurnStore(tmp_path / "jack.turn.db")
    big = "A" * 50000

    turn = await store.save_turn(
        embedder=EMBEDDER,
        messages=[{"role": "tool", "content": big, "tool_call_id": "c1"}],
    )

    found = store.turn(turn)
    assert found is not None
    assert big in json.dumps(found.messages), "the whole of it, not a digest"


@pytest.mark.parametrize(
    ("name", "head"),
    [
        ("jack", "jack"),
        ("jack/../jill", "jack_.._jill"),
        ("a/b", "a_b"),
        # Leading dots and slashes are stripped, so a traversal cannot survive
        # as a relative path.
        ("../../etc/passwd", "etc_passwd"),
        (" jack ", "jack"),
        (".jack", "jack"),
    ],
)
def test_an_agent_name_becomes_a_filename(name: str, head: str) -> None:
    """A name already fit to be a file is itself; a changed one keeps a digest.

    The readable head is still the sanitised name — that is what makes a
    directory listing legible — and the digest is what keeps two names that
    clean alike from sharing it.  A name that needed no change carries no
    digest: that is the half which makes the two families disjoint.
    """
    made = safe_agent_name(name)

    if name == head:
        assert made == head, "a name that is already a filename is not changed"
    else:
        assert made.startswith(f"{head}-"), made
        assert len(made) <= MAX_AGENT_NAME


def test_a_sanitised_name_is_already_a_filename() -> None:
    """**The answer is a fixed point**, and a subagent's identity depends on it.

    A subagent's directory name is the name it is recorded and addressed by, so
    `agent_dir`/`subagent_file` sanitise that name again on every later call.  A
    reduced name that changed on the second pass would address a directory
    nobody created — the sanitised spelling has to be one this function leaves
    alone.
    """
    for name in ("my agent", "a/b", ".jack", " jack ", "a" * 100):
        made = safe_agent_name(name)
        assert safe_agent_name(made) == made


def test_two_names_that_clean_alike_do_not_share_a_store() -> None:
    """**Injective, because it names a database.**  The sanitised spelling is
    not the identity: `my agent` and `my_agent` are two agents, and reading a
    replacement as the name gave them one `turns.db`, one cabinet and one
    schedule ledger between them, with nothing saying so.  A distinct raw name
    must keep a distinct directory.
    """
    for first, second in (
        ("my agent", "my_agent"),
        (".jack", "jack"),
        ("a/b", "a?b"),
        (" a", "a"),
    ):
        assert safe_agent_name(first) != safe_agent_name(second)


@pytest.mark.parametrize("name", ["..", "../", "...", "/", "", "  "])
def test_a_name_that_cannot_name_a_file_is_refused(name: str) -> None:
    """Saying no beats writing somewhere nobody intended."""
    with pytest.raises(ValueError):
        safe_agent_name(name)


def test_a_name_with_a_surrogate_is_sanitised_not_a_codec_error() -> None:
    """**The digest is of text a provider can emit.**  A lone surrogate cannot
    be UTF-8 encoded, so hashing the raw name raised `UnicodeEncodeError` out of
    `subagent_create` — the error class every stored string is normalised to
    prevent (`storable`).  A split emoji pair is the same shape arriving from a
    token stream."""
    for raw in ("a\ud800b", "a😀b"):
        made = safe_agent_name(raw)
        assert made.startswith("a_b-"), made
        assert safe_agent_name(made) == made


# --- browsing: the window, the page, and the two halves -----------------------


async def _turn(
    store: TurnStore, question: str, answer: str, *, at: str, tokens: int = 0
):
    return await store.save_turn(
        embedder=EMBEDDER,
        messages=[
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ],
        created_at=at,
        completed_at=at,
        token_count=tokens,
    )


@pytest.mark.asyncio
async def test_a_window_bounds_what_comes_back_and_what_total_counts(tmp_path) -> None:
    """`total` is the window's, not the table's.

    That is the number that answers "is there another page", and a total over
    the whole table would answer it wrongly for every window that is not the
    whole history.
    """
    store = TurnStore(tmp_path / "jack.turn.db")
    await _turn(store, "old", "a", at="2026-01-01T10:00:00+08:00")
    await _turn(store, "middle", "b", at="2026-06-01T10:00:00+08:00")
    await _turn(store, "new", "c", at="2026-10-01T10:00:00+08:00")

    records, total = store.turns(since="2026-05-01", limit=5)
    assert [table(record) for record in records] == ["new", "middle"]
    assert total == 2

    records, total = store.turns(since="2026-05-01", until="2026-09-30", limit=5)
    assert [table(r) for r in records] == ["middle"] and total == 1

    records, total = store.turns(limit=5)
    assert [table(r) for r in records] == ["new", "middle", "old"] and total == 3


@pytest.mark.asyncio
async def test_a_date_only_until_excludes_the_next_midnight(tmp_path) -> None:
    """A date names a whole day, and the day after starts outside it.

    `normalize_bound` advances a date-only `until` to the next local midnight
    because a moment column is compared inclusively; the boundary instant then
    fell inside the window, so a turn written at exactly 00:00 of the day after
    came back under an `until` that excluded it.  The moments are built in the
    runner's own zone so the assertion is about the rule and not about UTC+8.
    """
    store = TurnStore(tmp_path / "jack.turn.db")
    await _turn(store, "named day", "a", at=at(datetime(2026, 1, 1, 23, 59, 59)))
    await _turn(store, "next midnight", "b", at=at(datetime(2026, 1, 2, 0, 0, 0)))

    records, total = store.turns(until="2026-01-01", limit=5)
    assert [table(record) for record in records] == ["named day"]
    assert total == 1


@pytest.mark.asyncio
async def test_a_window_compares_instants_not_offset_strings(tmp_path) -> None:
    """The column holds local time with an offset, and offsets are not ordered.

    `01:15+00:00` is an hour and a bit after `00:30+01:00`, but as text it sorts
    first.  A window compared the strings, so the turn was silently outside a
    window that contained its instant — the case that appears around a DST
    change, and the one a UTC-only test lane never sees.
    """
    store = TurnStore(tmp_path / "jack.turn.db")
    await _turn(store, "before", "a", at="2026-10-25T00:15:00+00:00")
    await _turn(store, "after", "b", at="2026-10-25T01:15:00+00:00")

    records, total = store.turns(since="2026-10-25T01:30:00+01:00", limit=5)
    assert [table(record) for record in records] == ["after"] and total == 1

    records, total = store.turns(until="2026-10-25T01:30:00+01:00", limit=5)
    assert [table(record) for record in records] == ["before"] and total == 1


def table(record) -> str:
    return record.messages[0]["content"]


@pytest.mark.asyncio
async def test_a_relative_bound_is_resolved_before_it_reaches_sql(tmp_path) -> None:
    """A word a model wrote narrows the window like a date does."""
    store = TurnStore(tmp_path / "jack.turn.db")
    await _turn(store, "long ago", "a", at="2001-01-01T10:00:00+08:00")
    await _turn(store, "today", "b", at=now())

    records, total = store.turns(since="today", limit=5)
    assert [table(r) for r in records] == ["today"] and total == 1


@pytest.mark.asyncio
async def test_a_bound_in_no_grammar_is_refused_rather_than_matching_nothing(
    tmp_path,
) -> None:
    """The failure this window must never have: an answer that looks like one.

    SQLite compares an unknown string lexicographically and matches no rows, so
    a bound nobody understood used to read exactly like a history with nothing
    in it.
    """
    store = TurnStore(tmp_path / "jack.turn.db")
    await _turn(store, "anything", "a", at=now())

    with pytest.raises(InvalidTimeBound):
        store.turns(since="上个月", limit=5)


def test_a_bound_the_instant_conversion_cannot_place_is_a_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`time_window` promises `InvalidTimeBound` for a bound it cannot place.

    `normalize_bound` guards the calendar, and the *conversion to a `julianday`
    parameter* ran afterwards without that guard: `instant_bound` can raise
    `OSError` on a platform whose calendar stops earlier, and the day axis's
    `+1 day` can overflow.  A query then raised instead of refusing the bound.
    """
    from slife2.libs.store import index

    def unrepresentable(_bound: str) -> str:
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(index, "instant_bound", unrepresentable)
    with pytest.raises(InvalidTimeBound):
        index.time_window("2026-01-01", None)
    with pytest.raises(InvalidTimeBound):
        index.time_window(None, "2026-01-01")


@pytest.mark.asyncio
async def test_paging_walks_back_one_page_at_a_time(tmp_path) -> None:
    """Ten turns, three pages, each turn exactly once.

    Paging on `offset` is only safe because the order is the rowid's: the
    timestamps here are all identical, which is the case an ordering by
    `created_at` would resolve differently from one call to the next.
    """
    store = TurnStore(tmp_path / "jack.turn.db")
    for number in range(10):
        await _turn(store, f"turn {number}", "a", at="2026-10-07T10:00:00+08:00")

    seen: list[str] = []
    for offset in (0, 3, 6, 9):
        records, total = store.turns(limit=3, offset=offset)
        seen.extend(table(record) for record in records)
        assert total == 10

    assert seen == [f"turn {number}" for number in reversed(range(10))]
    assert len(set(seen)) == 10


def test_an_offset_past_sqlite_is_an_empty_page_not_an_overflow(tmp_path) -> None:
    """`page_window` is documented as every listing's window, and this store was
    not using it: an offset past the signed 64-bit range reached the `OFFSET`
    bind and raised instead of answering the page no row can be on."""
    store = TurnStore(tmp_path / "jack.turn.db")
    assert store.turns(limit=5, offset=2**63) == ([], 0)


@pytest.mark.asyncio
async def test_a_listing_carries_both_halves_of_the_exchange(tmp_path) -> None:
    """What was asked and what was answered, which no column holds.

    The turn is one list of messages, so the browse has to read both ends of it
    out — and the answer is the *last* assistant message with prose in it, not
    the last assistant message, which on a turn that called a tool is a message
    with no text at all.
    """
    store = TurnStore(tmp_path / "jack.turn.db")
    await store.save_turn(
        embedder=EMBEDDER,
        messages=[
            {"role": "user", "content": "what is 2+2?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "content": "4", "tool_call_id": "c1"},
            {"role": "assistant", "content": "It is 4."},
        ],
        created_at=now(),
        token_count=12,
    )

    (record,), _ = store.turns(limit=1)
    listing = record.to_listing()

    assert listing["user_message"] == "what is 2+2?"
    assert listing["assistant_message"] == "It is 4."
    assert set(listing) == {
        "turn_id",
        "created_at",
        "user_message",
        "assistant_message",
        "unreadable",
    }
    assert listing["unreadable"] is False
    assert listing["created_at"] and listing["turn_id"] == record.turn_id


@pytest.mark.asyncio
async def test_a_summary_rewrites_the_text_the_turn_is_found_by(tmp_path) -> None:
    """The keyword index is a copy, so a summary has to rewrite it too.

    The vector is the conversation's, deliberately: a summary is a retrieval
    hook for the words leg, not a second description to embed.
    """
    store = TurnStore(tmp_path / "jack.turn.db")
    await store.save_turn(
        embedder=EMBEDDER,
        messages=[
            {"role": "user", "content": "what is the plan?"},
            {"role": "assistant", "content": "…"},
        ],
        created_at=now(),
    )

    assert store.update_summary(1, summary="the quarterly forecast", tags="planning")
    record = store.turn(1)
    assert (record.summary, record.tags) == ("the quarterly forecast", "planning")
    found = await store.recall(query="forecast", embedder=EMBEDDER)
    assert [turn_id for turn_id, _ in found][0] == 1

    # A call that names only tags keeps the summary it did not mention.
    assert store.update_summary(1, tags="budget")
    record = store.turn(1)
    assert (record.summary, record.tags) == ("the quarterly forecast", "budget")
    assert not store.update_summary(99, summary="nowhere")
    assert not store.update_summary(1)


@pytest.mark.asyncio
async def test_a_cut_message_says_it_was_cut(tmp_path) -> None:
    """`…`, because a silent cut is a short answer somebody acts on.

    The listing is what a caller decides from; it has no way to know the message
    continued except by being told.
    """
    store = TurnStore(tmp_path / "jack.turn.db")
    await _turn(store, "x" * 5000, "y" * 5000, at=now())

    (record,), _ = store.turns(limit=1)
    listing = record.to_listing(chars=10)

    assert listing["user_message"] == "x" * 10 + "…"
    assert listing["assistant_message"] == "y" * 10 + "…"


@pytest.mark.asyncio
async def test_an_image_is_not_what_gets_stored(tmp_path) -> None:
    """The bytes stop at the model; the record keeps a note saying they were
    there.

    Ten megabytes of screenshot on the first message would be megabytes carried
    into every later read of the turn — and `turn_read` is a tool a model calls
    by itself.  What is *not* lost is which file it was: the person's words
    naming it are still in the text.
    """
    store = TurnStore(tmp_path / "jack.turn.db")
    await store.save_turn(
        embedder=EMBEDDER,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this? cat.png"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + "A" * 4000},
                    },
                ],
            },
            {"role": "assistant", "content": "A cat."},
        ],
        created_at=now(),
    )

    (record,), _ = store.turns(limit=1)
    text = message_text(record.messages[0]["content"])

    assert "cat.png" in text, "the file is still named, so it can be sent again"
    assert "image/png" in text and "not stored" in text
    assert "~2 KB" in text, "how big it was, so a reader knows what it is missing"
    assert "A" * 100 not in text

    # And nothing anywhere in the row holds the payload.
    with sqlite3.connect(store.path) as connection:
        raw = connection.execute("SELECT messages FROM turn").fetchone()[0]
    assert "A" * 100 not in raw


@pytest.mark.asyncio
async def test_the_image_is_still_there_for_the_turn_that_used_it(tmp_path) -> None:
    """What the live conversation holds is not what the database holds.

    `save_turn` is called while the model that just read the picture may still
    be reasoning about it, so the caller's list is not the thing to rewrite.
    """
    store = TurnStore(tmp_path / "jack.turn.db")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this? cat.png"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAAA"},
                },
            ],
        }
    ]

    await store.save_turn(embedder=EMBEDDER, messages=messages, created_at=now())

    assert messages[0]["content"][1]["type"] == "image_url"


def test_the_stored_note_is_the_one_the_live_drop_leaves() -> None:
    """One sentence for one attachment, whichever side dropped the pixels.

    Two spellings would be two claims about the same picture, and the model has
    no way to tell which of them is the lie — the stored note is what a restored
    turn reads, and after a turn dies at the provider it is what the live
    conversation reads too.
    """
    part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}

    stored = strip_images([{"role": "user", "content": [part]}])

    assert stored[0]["content"][0]["text"] == attachments.image_note(part)


@pytest.mark.asyncio
async def test_a_turn_is_read_back_by_its_id(tmp_path) -> None:
    store = TurnStore(tmp_path / "jack.turn.db")
    first = await _turn(store, "first", "a", at=now())
    await _turn(store, "second", "b", at=now())

    found = store.turn(first)
    assert found is not None and found.messages[0]["content"] == "first"
    assert store.turn(999) is None


@pytest.mark.asyncio
async def test_a_turn_id_no_row_can_have_is_absent_rather_than_an_overflow(
    tmp_path,
) -> None:
    """A rowid is a signed 64-bit integer, and a bigger Python int fails the bind.

    The store's contract is `None` for an id that does not resolve.  A model
    that wrote more digits than SQLite holds named exactly that, so the answer
    is the same absence — `OverflowError` out of the query is the internal
    error the tool's `no turn …` sentence exists to replace.
    """
    store = TurnStore(tmp_path / "jack.turn.db")
    await _turn(store, "first", "a", at=now())

    assert store.turn(2**63) is None
    assert store.update_summary(2**63, summary="nowhere") is False


# --- the catalogue, and the argument it must be given -------------------------


def test_a_catalogue_nobody_told_the_config_keeps_its_rows(tmp_path) -> None:
    """**The destructive default**, which is what `known` is not allowed to be.

    `reset` withdraws the rows of a source the config no longer names — the
    rows, their vectors and their keyword documents — and a store told nothing
    cannot tell a stale row from one whose section it was never given.  That was
    the *default*: `known=()` meant "the config names nothing", so constructing
    a catalogue without the argument deleted every `plugin`/`mcp`/`rest` row in
    the file as it opened, and a `tool_search` afterwards answered about a
    catalogue nothing had gone wrong with.  A caller that has read the config
    passes the set (`slife2.plugins.toolhub.server.configured_sources`); a caller that has not
    passes nothing, and nothing is what the boot pass then does.
    """
    path = tmp_path / "tools.db"
    ToolStore(path, threshold=10, known={"arxiv"})  # creates the schema
    with sqlite3.connect(path) as connection:
        # Raw, because the point is the *open* and not the merge: one row of a
        # source the config does name.
        connection.execute(
            "INSERT INTO tool (name, category, source_id)"
            " VALUES ('arxiv__search', 'mcp', 'arxiv')"
        )

    ToolStore(path, threshold=10)  # ← the store nobody told anything

    with sqlite3.connect(path) as connection:
        names = [row[0] for row in connection.execute("SELECT name FROM tool")]
    assert names == ["arxiv__search"], "a store told nothing deleted its catalogue"


def test_a_catalogue_that_is_told_forgets_what_the_config_dropped(tmp_path) -> None:
    """The other half, so the fix is a distinction rather than a removal.

    A caller that *has* read the config says so by passing the set, and the boot
    pass keeps its meaning: a stored source the set does not name is one nothing
    will ever declare again, so it is deleted rather than marked — an entry the
    operator removed has to stop being a search hit at the next start as well as
    during the run.
    """
    path = tmp_path / "tools.db"
    ToolStore(path, threshold=10, known={"arxiv", "gone"})  # creates the schema
    with sqlite3.connect(path) as connection:
        connection.execute(
            "INSERT INTO tool (name, category, source_id) VALUES"
            " ('arxiv__search', 'mcp', 'arxiv'), ('gone__thing', 'mcp', 'gone')"
        )

    ToolStore(path, threshold=10, known={"arxiv"})  # a restart, after `gone` went

    with sqlite3.connect(path) as connection:
        names = [row[0] for row in connection.execute("SELECT name FROM tool")]
    assert names == ["arxiv__search"]


def test_a_store_closes_its_connection_when_the_call_ends(tmp_path, monkeypatch):
    """**`with sqlite3.connect(...)` commits; it does not close.**

    Which is how a conversation's file came to stay open for as long as the
    collector took to notice — minutes, in a daemon — and on Windows an open
    handle is a file nobody else can delete: `subagent_remove` failed with
    `[WinError 32] … turns.db` on a subagent whose last turn had been answered
    long before.  The fix is `TurnStore._connect` yielding inside a `finally` that
    closes, so the assertion here is that the close happens at all — the file's
    deletability is what a Windows-only test would have to say, and this is the
    fact underneath it.
    """
    closed: list[str] = []

    class Connection:
        """A connection that records the one thing this test is about."""

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def executescript(self, script):
            return self

        def execute(self, *args, **kwargs):
            return self

        def __iter__(self):
            # `_report_old_schema` asks `PRAGMA table_info` for the column list;
            # this fake has none, which is a state the report can read.
            return iter(())

        def fetchone(self):
            return (0,)

        def close(self):
            closed.append("closed")

    monkeypatch.setattr("slife2.libs.store.index.connect_to", lambda path: Connection())
    TurnStore(tmp_path / "turns.db")

    assert closed == ["closed"], "the connection outlived the call"


@pytest.mark.parametrize(
    "name", ["NUL", "nul", "CON", "aux", "COM1", "LPT9", "NUL.txt", "nul.tar.gz"]
)
def test_a_windows_device_name_is_not_an_agent_directory(name: str) -> None:
    """**`agents/NUL` is not a directory, however Windows spells the device.**

    `NUL`, `NUL.txt` and `nul.tar.gz` all resolve to the null device, so an
    agent created with one of those names had a `turns.db` that could not open —
    `--agent nul` or `subagent_create(name="nul")` reached it.  The name is
    treated like every other one the sanitiser must change: prefixed and
    digested, so it is a filename and still names one agent.
    """
    made = safe_agent_name(name)

    assert made != name
    assert made.split(".", 1)[0].casefold() not in WINDOWS_RESERVED_NAMES, made
    assert len(made) <= MAX_AGENT_NAME
    assert safe_agent_name(made) == made
    if "." in name:
        assert made.endswith(name[name.index(".") :]), "the extension is kept"


def test_a_device_name_does_not_collide_with_its_underscored_spelling() -> None:
    """`NUL` and a real agent called `_NUL` are two names; the digest keeps them apart."""
    assert safe_agent_name("NUL") != safe_agent_name("_NUL")
