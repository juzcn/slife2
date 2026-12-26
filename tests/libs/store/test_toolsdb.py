"""The tool catalogue, on its own.

`tests/plugins/toolhub/test_toolhub.py` reaches it through a hub and two MCP
hops, so what it can assert is what survives the trip.  These are about the
store itself: what a
merge does to the rows, what the gate answers, who the budget may take out, and
what the two search legs find.  The store is where the four things the whole
design rests on are decided — a name is a row's identity, off is not down, the
load state is the model's with the operator's `autoload` list as its one
baseline, and a name beginning with `_` is the harness's.

The embedder is the deterministic stub, for the reason
`tests/libs/store/test_db.py` gives: these are about what the store does with a
vector, not about the model that
produced it.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time

import pytest

import slife2.helpers.timeouts as _T
from slife2.libs.store import textindex
from slife2.libs.store.catalogue import (
    DEFAULT_TOOL_PAGE,
    LOADED,
    NOT_APPLICABLE,
    STATUS_DISABLED,
    STATUS_ENABLED,
    STATUS_ERROR,
    UNLOADED,
    ToolStore,
)
from slife2.libs.store.index import connect_to, connection_to, fuse_ranked
from tests.fakes import StubEmbedder

pytestmark = pytest.mark.unit

#: Saving a row embeds it, and the vectors have to be comparable for a semantic
#: assertion to mean anything — see `tests.fakes.StubEmbedder`.
EMBEDDER = StubEmbedder()


def store_at(tmp_path, **kwargs) -> ToolStore:
    """A catalogue with the defaults these tests want: room to hold everything.

    `autoload` is the operator's `tool_schema.tool_load.autoload`: the tool names that start
    loaded and that the budget may not take.  It is a construction argument for
    the same reason `threshold` is — the two are one section of one config, read
    where the catalogue is opened — and it is a list of *names*, not of sources,
    because one server may offer ninety tools of which two are wanted.
    """
    return ToolStore(
        tmp_path / "tools.db",
        threshold=kwargs.pop("threshold", 100),
        autoload=kwargs.pop("autoload", ()),
        known=kwargs.pop("known", None),
    )


def tool(
    name: str, description: str = "Does a thing.", schema: str = "", **extra
) -> dict:
    """One row of a source's tool list, in the shape the hub sends.

    `extra` is for the families with no connection, whose rows may carry a
    `status`: a connected source's verdict is the runtime's to write
    (`slife2.libs.store.catalogue._plan`).
    """
    return {
        "name": name,
        "description": description,
        "remote_name": name.split("__", 1)[-1],
        "schema": schema,
        **extra,
    }


def merge(
    store: ToolStore,
    source: str,
    category: str,
    rows: list[dict],
) -> dict:
    """One source's list, merged.  The embedder is a parameter of the real call."""
    return asyncio.run(store.merge(source, category, rows, embedder=EMBEDDER))


def rows_in(store: ToolStore) -> list[tuple]:
    """The stored rows, as `(name, status, load_status)` — ordered for comparing."""
    with sqlite3.connect(store.path) as connection:
        return connection.execute(
            "SELECT name, status, load_status FROM tool ORDER BY name"
        ).fetchall()


# --- the merge: four outcomes, and no fifth -----------------------------------


def test_a_new_tool_is_added_and_a_steady_state_writes_nothing(tmp_path) -> None:
    """The delta contract, which is what makes a per-call merge affordable.

    The hub merges a source's whole list every time it lists one, so a merge
    that rewrote every row would rewrite the keyword document with it — and a
    steady state has to cost one comparison per tool and not one write.
    """
    store = store_at(tmp_path)
    first = merge(store, "arxiv", "mcp", [tool("arxiv__search")])
    assert first["inserted"] == ["arxiv__search"]

    again = merge(store, "arxiv", "mcp", [tool("arxiv__search")])
    assert again["inserted"] == []
    assert again["updated"] == []
    assert again["skipped"] == 1, "one row, compared and left alone"


def test_a_tool_whose_description_moved_is_updated(tmp_path) -> None:
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool("arxiv__search", "Search papers.")])
    moved = merge(
        store, "arxiv", "mcp", [tool("arxiv__search", "Search papers by author.")]
    )

    assert moved["updated"] == ["arxiv__search"]
    with sqlite3.connect(store.path) as connection:
        description = connection.execute(
            "SELECT description FROM tool WHERE name = 'arxiv__search'"
        ).fetchone()[0]
    assert description == "Search papers by author."


def test_a_tool_the_source_dropped_is_deleted(tmp_path) -> None:
    """A list is the whole truth about a source: a name missing from it is gone.

    And the row's derived parts go with it — the keyword document and the
    vectors — because a hit that resolves to no row is a search that returns a
    name nothing can answer for.
    """
    store = store_at(tmp_path)
    merge(
        store, "arxiv", "mcp", [tool("arxiv__a"), tool("arxiv__b", schema="{'q': 1}")]
    )
    dropped = merge(store, "arxiv", "mcp", [tool("arxiv__a")])

    assert dropped["purged"] == ["arxiv__b"]
    assert [row[0] for row in rows_in(store)] == ["arxiv__a"]
    with sqlite3.connect(store.path) as connection:
        chunks = connection.execute(
            "SELECT COUNT(*) FROM tool_chunk WHERE name = 'arxiv__b'"
        ).fetchone()[0]
    assert chunks == 0


def test_a_name_belonging_to_another_source_is_refused(tmp_path) -> None:
    """`name` is the row's identity, so two sources cannot own one.

    Refused rather than written over: silently replacing somebody's tool is how
    a model calls `search` and reaches a different server than the one it read
    about.  The whole merge fails, so nothing of the second source is
    half-recorded either.
    """
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool("arxiv__search")])

    with pytest.raises(ValueError, match="already arxiv's tool"):
        merge(store, "other", "mcp", [tool("arxiv__search")])
    assert [row[0] for row in rows_in(store)] == ["arxiv__search"]


def test_two_remote_names_that_sanitise_alike_are_refused(tmp_path) -> None:
    """The catalogue's name is a row's identity, and sanitising can lose one.

    A provider accepts only letters, digits, underscore and hyphen, so a
    server's `read.file` and its `read_file` both become `fake__read_file`.
    Keeping the first and warning would record one tool and make the one
    advertised name run it — the second tool vanishes, and a model that read
    about it calls something else.  That is the collision `sanitise` says the
    catalogue refuses; a genuine repeat (one remote name listed twice) stays
    the no-op it was.
    """
    store = store_at(tmp_path)

    with pytest.raises(ValueError, match="both become"):
        merge(
            store,
            "fake",
            "mcp",
            [
                tool("fake__read_file", remote_name="read.file"),
                tool("fake__read_file", remote_name="read_file"),
            ],
        )
    assert rows_in(store) == [], "a refused listing records nothing"


def test_a_name_claimed_between_the_plan_and_the_write_is_the_same_refusal(
    tmp_path,
) -> None:
    """**The collision the plan could not see is still a refusal, not a fault.**

    A merge is planned, embedded, then applied, so two sources listing one name
    at once can both plan: the winner writes, and the loser's insert trips the
    primary key.  Read as a catalogue failure that would fail every turn's list
    and name the file rather than the source — but it is the same naming fact
    `_plan` refuses, and the loser's whole transaction rolls back with it.

    The collision is forced at the seam rather than raced: plan source B, let A
    write, then apply B's stale plan.
    """
    store = store_at(tmp_path)
    plan = store._plan("other", "mcp", [tool("other__one"), tool("arxiv__search")])
    merge(store, "arxiv", "mcp", [tool("arxiv__search")])

    with pytest.raises(ValueError, match="already arxiv's tool"):
        store._apply(plan, {})
    assert [row[0] for row in rows_in(store)] == ["arxiv__search"], (
        "the loser's transaction rolled back whole"
    )


def test_a_second_writer_queues_instead_of_meeting_the_busy_timeout(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**A start-up lists every source at once, so its merges are concurrent.**

    The file has one writing *process* by design — the hub — which is not the
    same as one writing *coroutine*: sixteen sources answer together, and
    SQLite arbitrated the sixteen merges with `storage.sqlite_busy`, a
    wall-clock promise a loaded runner broke.  Two of sixteen Windows CI
    writers met the timeout five seconds in, and `database is locked` is read
    as a catalogue that is not working, which fails the whole list.  The store
    queues its own writers now; this is that queue, with the timeout cut to ten
    milliseconds so a writer that is *not* queued fails while the first one is
    still inside its transaction.
    """
    monkeypatch.setattr(_T.timeouts.storage, "sqlite_busy", 0.01)
    store = store_at(tmp_path)
    started = threading.Event()

    def holding() -> None:
        with store._connect(write=True) as connection:
            connection.execute(
                "INSERT INTO meta (key, value) VALUES ('probe', 'held')"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value"
            )
            started.set()
            # The transaction is open across this sleep, which is the window a
            # second writer would meet as SQLITE_BUSY if the store did not
            # queue it.
            time.sleep(0.2)

    first = threading.Thread(target=holding)
    first.start()
    try:
        assert started.wait(5), "the first writer never opened its transaction"
        with store._connect(write=True) as connection:
            connection.execute(
                "INSERT INTO meta (key, value) VALUES ('probe', 'queued')"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value"
            )
    finally:
        first.join()

    with store._connect() as connection:
        value = connection.execute(
            "SELECT value FROM meta WHERE key = 'probe'"
        ).fetchone()[0]
    assert value == "queued", "both writes landed, and in order"


def test_a_tool_whose_name_is_whitespace_is_no_name_either(tmp_path) -> None:
    """**A blank name is skipped, and the index sync stays finite.**

    It is the same fact as "a tool with no name is one nothing could call", and
    it is not cosmetic: `tool_document` builds a row's chunk text out of its
    name, `embed_chunks` drops every paragraph that strips to empty, and
    `tools_without_vectors` asks for rows with *no* chunk row — so such a row is
    written with no chunk and then selected again for ever.  `sync_indexes`
    terminates on "a selected row is no longer missing", and the hub awaits it
    while building its store, so one such tool from any source stopped every
    turn of every home with nothing said and a core spinning.
    """
    store = store_at(tmp_path)
    outcome = merge(store, "px", "mcp", [tool(" "), tool("px__real")])

    assert outcome["skipped"] == 1
    assert [row[0] for row in rows_in(store)] == ["px__real"]

    # The loop the row would have made infinite, bounded so that a regression
    # fails in seconds rather than hanging the suite.
    done = asyncio.run(asyncio.wait_for(store.sync_indexes(EMBEDDER), timeout=5))
    assert "identity" in done, "the sync returned rather than selecting the row again"


def test_a_tool_description_that_cannot_be_encoded_does_not_lose_the_source(
    tmp_path,
) -> None:
    """A lone surrogate is normalised, not an insert that fails the whole list.

    The description is model/server text, the same class `storable` exists for
    on a turn's body.  Before it was applied here, one such description failed
    the transaction and stored none of that source's tools.
    """
    store = store_at(tmp_path)

    merge(
        store,
        "px",
        "mcp",
        [tool("px__a", description="half a character: \ud83d"), tool("px__b")],
    )

    assert [row[0] for row in rows_in(store)] == ["px__a", "px__b"]
    with sqlite3.connect(store.path) as connection:
        description = connection.execute(
            "SELECT description FROM tool WHERE name = 'px__a'"
        ).fetchone()[0]
    assert description == "half a character: �"


def test_a_stored_blank_tool_does_not_hang_the_index_sync(tmp_path) -> None:
    """A blank row an older build could have written owes no vector.

    `tools_without_vectors` selects rows with *no* chunk row, and an empty
    document can never get one — so the row must be filtered, and the batch
    bound applied after the filter.  A `LIMIT` before it would let a page of
    blank rows end the loop with real rows behind them still unembedded.
    """
    store = store_at(tmp_path)
    with store._connect(write=True) as connection:
        connection.executemany(
            "INSERT INTO tool (name, category, source_id) VALUES (?, 'mcp', 'px')",
            [(" " * (index + 1),) for index in range(64)],
        )
    merge(store, "px", "mcp", [tool("px__real")])

    done = asyncio.run(asyncio.wait_for(store.sync_indexes(EMBEDDER), timeout=5))

    assert "identity" in done, "the sync returned rather than spinning"
    with store._connect() as connection:
        chunks = connection.execute(
            "SELECT COUNT(*) FROM tool_chunk WHERE name = 'px__real'"
        ).fetchone()[0]
    assert chunks, "the row behind the blank page was still embedded"


def test_a_source_that_answers_again_puts_its_rows_back(tmp_path) -> None:
    """`error` is a verdict about now, and the next successful list withdraws it.

    The load state is not touched by any of it: what the model decided is not a
    thing a reconnect gets to have an opinion about.
    """
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool("arxiv__search")])
    store.set_load("arxiv__search", LOADED)
    store.set_source_state("arxiv", STATUS_ERROR)
    assert rows_in(store)[0][1] == STATUS_ERROR

    merge(store, "arxiv", "mcp", [tool("arxiv__search")])
    assert rows_in(store)[0] == ("arxiv__search", "enabled", LOADED)


def test_a_source_that_answers_again_is_re_enabled_without_rewriting_the_row(
    tmp_path,
) -> None:
    """The re-enable is the *reconnect*, and not an update to a row that moved.

    A `mcp:` entry's rows carry no verdict of their own (`slife2.libs.plugin.family`),
    because the runtime is the only thing that can say whether a connection is
    answering — so a source that recovers puts back what the verdict withdrew
    through `_apply`'s reconnect, and the merge answers `updated: []` because
    nothing about the tool itself moved.

    **The difference is not bookkeeping.**  The update path rewrites the row's
    keyword document, so a family that stamped its own `enabled` on every row
    turned every boot into a full rewrite of the catalogue: the boot pass
    withdrew the verdict on each row of every `mcp:` entry, and the declaration
    wrote each one straight back as a "change" — measured on the real catalogue,
    239 rows per restart, logged as `0 added, N changed` about a config nobody
    edited.  `tool()` below sends no `status`, which is the shape the family
    sends.
    """
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool("arxiv__search")])
    store.set_source_state("arxiv", STATUS_ERROR)
    assert rows_in(store)[0][1] == STATUS_ERROR

    again = merge(store, "arxiv", "mcp", [tool("arxiv__search")])
    assert again["reconnected"] == ["arxiv__search"]
    assert again["updated"] == [], "the row did not move; only its verdict did"
    assert rows_in(store)[0][1] == STATUS_ENABLED


def test_rows_and_vectors_are_written_together(tmp_path) -> None:
    """There is no window in which a row is stored and unindexed.

    The merge embeds what changed *before* it writes, so a merge that cannot
    embed stores nothing — which is the turn store's arrangement and the reason
    there is no drainer and no "the index is not ready" state.
    """
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool("arxiv__a", schema='{"q": "a query"}')])

    with sqlite3.connect(store.path) as connection:
        chunks = connection.execute("SELECT COUNT(*) FROM tool_chunk").fetchone()[0]
    assert chunks == 1, "the schema is embeddable, so it has a vector"

    # A row that declares nothing still has a vector: what a tool is *about* is
    # its name and description, and "open a page and take a screenshot" is a
    # description rather than an argument list.  The *schema* column holds only
    # the parameters, never the whole tool definition, and a tool with none is
    # exactly the kind a model looks for by what it does.
    merge(
        store,
        "arxiv",
        "mcp",
        [tool("arxiv__a", schema='{"q": "a query"}'), tool("arxiv__b")],
    )
    with sqlite3.connect(store.path) as connection:
        names = [row[0] for row in connection.execute("SELECT name FROM tool_chunk")]
    assert names == ["arxiv__a", "arxiv__b"]

    # A schema that moves takes its vectors with it: they were made from text
    # that is no longer there — and the new text gets its own, in the same
    # transaction, so nothing is ever left unindexed.
    merge(store, "arxiv", "mcp", [tool("arxiv__a"), tool("arxiv__b")])
    with sqlite3.connect(store.path) as connection:
        kept = connection.execute(
            "SELECT name, COUNT(*) FROM tool_chunk GROUP BY name ORDER BY name"
        ).fetchall()
    assert kept == [("arxiv__a", 1), ("arxiv__b", 1)]


def test_a_stale_file_is_rebuilt_rather_than_migrated(tmp_path) -> None:
    """`CREATE TABLE IF NOT EXISTS` never touches an existing table.

    So a file written by another build keeps its own columns and its own CHECK
    for as long as it lives, and the first INSERT fails with something that
    reads like a bug in this code.  This module has no migration layer — the
    rows are derived from servers that can be asked again, and the only thing
    that is not derived is the loaded set, which a model can restore with one
    call each — so the answer is to empty it and build it again.
    """
    path = tmp_path / "tools.db"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE tool (name TEXT PRIMARY KEY, nonsense TEXT)")

    store = ToolStore(path, threshold=100)
    merge(store, "arxiv", "mcp", [tool("arxiv__search")])
    assert [row[0] for row in rows_in(store)] == ["arxiv__search"]


def test_a_catalogue_from_before_the_use_stamp_is_rebuilt(tmp_path) -> None:
    """The upgrade this change is, and the reason it needs no migration.

    A file written before `last_used` existed has every other column, so the
    test above — a table that is obviously nothing like this one — is not the
    case anybody will actually meet.  This is: the check is the column set in
    *both* directions, so a table that is merely missing one is as stale as one
    carrying a column nothing writes.  Nothing is carried over: the rest of the
    row is derived from servers that can be asked again, and the loaded set is
    restored by the model with one `func_tool_load` each.
    """
    path = tmp_path / "tools.db"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE tool (name TEXT PRIMARY KEY, description TEXT,"
            " category TEXT, source_id TEXT, remote_name TEXT, schema TEXT,"
            " status TEXT, load_status TEXT, last_loaded TEXT)"
        )

    store = ToolStore(path, threshold=100)
    merge(store, "arxiv", "mcp", [tool("arxiv__search")])
    assert [row[0] for row in rows_in(store)] == ["arxiv__search"]


def test_a_file_whose_check_predates_a_value_is_rebuilt(tmp_path) -> None:
    """A closed domain is what decides an INSERT, and there are three of them.

    A file whose `category` list is current and whose `status` list is not is
    the case a category-only check waves through: every column is there, the
    open succeeds, and the first verdict that is neither `enabled` nor
    `disabled` raises `IntegrityError` *inside* a tool call — where the hub
    reads it as the db refusing one caller's data and carries on, every turn.
    """
    path = tmp_path / "tools.db"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE tool (name TEXT PRIMARY KEY, description TEXT,"
            " category TEXT CHECK (category IN ('plugin','mcp','rest','skill')),"
            " source_id TEXT, remote_name TEXT, schema TEXT,"
            " status TEXT CHECK (status IN ('enabled','disabled')),"
            " load_status TEXT, last_loaded TEXT, last_used TEXT)"
        )

    store = ToolStore(path, threshold=100)
    merge(store, "arxiv", "mcp", [tool("arxiv__search")])

    assert store.set_source_state("arxiv", STATUS_ERROR) == 1, "a verdict was refused"
    assert rows_in(store) == [("arxiv__search", STATUS_ERROR, UNLOADED)]


def test_a_catalogue_deleted_under_a_running_store_is_rebuilt(tmp_path) -> None:
    """A deleted file is a new, empty one, and the store owns it.

    The hub keeps one store per home for as long as it lives and ensures the
    schema only at construction.  Deleting one home's catalogue — the remedy a
    schema change invites, and one a person can do without touching the daemons
    every *other* home is being served by — left every later statement failing
    `no such table: tool` against the empty file the next connection created.
    The store checks that the path still holds the file it opened, and builds a
    replacement rather than failing until the hub is restarted.

    The replacement is not always a *different* file to the filesystem, which
    is the test below.
    """
    store = store_at(tmp_path)
    path = tmp_path / "tools.db"

    path.unlink()
    assert store.count() == 0, "the file is gone"

    path.unlink()
    with sqlite3.connect(path):
        pass
    assert store.count() == 0, "another, empty file is at the same path"


def test_a_recreated_file_that_reuses_its_identity_is_still_rebuilt(
    tmp_path, monkeypatch
) -> None:
    """**The pair is not an identity**, so the file has to say which file it is.

    ext4 hands the freed inode straight to the next file created in that
    directory, so the empty replacement presents the `(st_dev, st_ino)` this
    store recorded for the catalogue it replaced — and the check above waves it
    through, leaving every statement to fail `no such table: tool` (ubuntu CI;
    this machine's filesystem did not reuse it, so the test above passes here).
    The store therefore reads the marker `_ensure_schema` writes into the file,
    which a recreated file cannot carry.

    The reuse is made to happen rather than raced for: what the filesystem does
    by chance, the test does every time.
    """

    def same_file(_store: ToolStore) -> tuple[int, int]:
        """The pair the path answers with, whatever file it holds."""
        return (1, 1)

    monkeypatch.setattr(ToolStore, "_file_identity", same_file)
    store = store_at(tmp_path)
    path = tmp_path / "tools.db"

    path.unlink()
    with sqlite3.connect(path):
        pass  # what a connection to the deleted path leaves behind
    assert store.count() == 0, "the replacement is rebuilt despite the same pair"


def test_a_catalogue_copied_over_the_live_path_is_rebuilt(tmp_path) -> None:
    """**`cp` keeps the inode and the marker, so neither is an identity.**

    A file from another build written over the live path presents the identity
    pair this store recorded and the `application_id` it stamped — so the
    file-identity check waved it through and every write its schema rejected
    failed the tool list, one row at a time.  The `tool` table's shape is what
    actually decides whether a write is accepted, so the open check reads it
    too (`_holds_our_file`, `_tool_table`).
    """
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool("arxiv__search")])
    path = tmp_path / "tools.db"
    row_before = store.count()
    assert row_before == 1

    # The copy: same file (so the same device/inode), same marker, an older
    # schema, and a row in it.
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TABLE tool")
        connection.execute(
            "CREATE TABLE tool (name TEXT PRIMARY KEY, description TEXT)"
        )
        connection.execute("INSERT INTO tool (name, description) VALUES ('old', 'x')")
        connection.execute("PRAGMA application_id = 0x534C4632")

    assert store.count() == 0, (
        "the stale schema was served: a row the old table held was still there"
    )
    # The rebuild is whole: this build's columns are back, and a write the old
    # CHECK would have refused lands.
    merge(store, "arxiv", "mcp", [tool("arxiv__search")])
    assert rows_in(store) == [("arxiv__search", STATUS_ENABLED, UNLOADED)]


def test_a_catalogue_without_the_marker_is_adopted_rather_than_rebuilt(
    tmp_path,
) -> None:
    """The marker decides *which file*, not *which schema*.

    A catalogue written by the build before the marker has the current columns
    and no marker, and it is still this build's file.  Staleness remains the
    column check at construction (`_rebuild_if_stale`), so the upgrade keeps the
    rows — and the model's loaded set with them — and only stamps the marker.
    """
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool("arxiv__search")])
    with sqlite3.connect(store.path) as connection:
        connection.execute("PRAGMA application_id = 0")

    again = ToolStore(store.path, threshold=100)
    assert rows_in(again) == [("arxiv__search", STATUS_ENABLED, UNLOADED)]


def test_reconfiguring_applies_an_edited_autoload(tmp_path) -> None:
    """The hub keeps a store open for its whole life, so an edit must reach it.

    A store's `tool_load` was fixed at construction, and the hub serving every
    home lives as long as the machine's stack.  Restarting the agent reuses the
    hub, so an edited list reached every reader but the catalogue: the window
    kept showing the old loaded set until the daemons were restarted, which one
    home's edit cannot ask of the others.  `ToolStore.reconfigure` is the pass
    that applies the operator's baseline to the rows already there — and only
    that baseline: a name added to the list loads, and one taken off it keeps
    the state it had.
    """
    store = store_at(tmp_path)
    merge(store, "toolhub", "plugin", [tool("turn_read")])
    assert rows_in(store) == [("turn_read", STATUS_ENABLED, UNLOADED)]

    store.reconfigure(threshold=100, autoload=["turn_read"], known={"toolhub"})
    assert rows_in(store) == [("turn_read", STATUS_ENABLED, LOADED)]

    store.reconfigure(threshold=100, autoload=(), known={"toolhub"})
    assert rows_in(store) == [("turn_read", STATUS_ENABLED, LOADED)], (
        "an edit stops the protection; it does not unload"
    )


def test_a_skill_row_carries_no_load_state(tmp_path) -> None:
    """`n/a` is what the column documents for a skill, and what its filter means.

    A skill is a document the hub reads, not a tool behind a connection: there
    is no load step for "not loaded yet" to describe, and `tool_search`'s
    `load_status` filter says `n/a` for exactly this row — so a skill stored as
    `unloaded` is one the model is told to load and can never find.
    """
    store = store_at(tmp_path)
    merge(store, "skills", "skill", [tool("skill:browser-harness")])

    assert rows_in(store) == [("skill:browser-harness", STATUS_ENABLED, NOT_APPLICABLE)]


def test_a_move_that_is_not_the_document_does_not_re_embed(tmp_path) -> None:
    """A vector is of the name, the description and the schema — nothing else.

    So a `remote_name` that moved leaves the document byte-identical, and
    re-embedding it would buy the same vector for the price of an embedding
    call and a rewritten row on a path that runs every time a server is
    listed.
    """
    embedder = StubEmbedder()
    store = store_at(tmp_path)
    asyncio.run(store.merge("arxiv", "mcp", [tool("arxiv__search")], embedder=embedder))
    before = len(embedder.calls)

    renamed = tool("arxiv__search")
    renamed["remote_name"] = "search_v2"
    answer = asyncio.run(store.merge("arxiv", "mcp", [renamed], embedder=embedder))

    assert answer["updated"] == ["arxiv__search"], "the row did move"
    assert len(embedder.calls) == before, "a renamed tool was embedded again"
    with sqlite3.connect(store.path) as connection:
        assert connection.execute("SELECT remote_name FROM tool").fetchall() == [
            ("search_v2",)
        ]


# --- the boot pass: off is not down -------------------------------------------


def test_the_boot_pass_forgets_only_what_the_config_cannot_justify(tmp_path) -> None:
    """A source the config still names is the hub's to speak for, not this file's.

    Whether a server is *answering* is a fact about connections, and this store
    holds none — so touching its rows on the way up would be a guess, and a
    visible one: a db restarted under a running hub would report every tool as
    unusable while the model was still holding and calling them.  What the config
    can speak to on its own is a source it no longer names at all, and that is a
    *removal*: the entry is gone, so its rows go with it rather than sitting in
    the catalogue as a search hit marked "not answering" about a server nobody
    is asking.  `slife2.plugins.toolhub.server.Upstream.declare` does the same thing for the
    moment the entry is taken out while slife2 is running.
    """
    path = tmp_path / "tools.db"
    store = ToolStore(path, threshold=100)
    merge(store, "arxiv", "mcp", [tool("arxiv__search")])
    merge(store, "gone", "mcp", [tool("gone__thing")])

    # A new run: `arxiv` is still configured, `gone` is not.
    again = ToolStore(path, threshold=100, known={"arxiv"})
    assert rows_in(again) == [("arxiv__search", "enabled", "unloaded")], (
        "left alone: the hub is about to say whether it is answering"
    )


def test_a_source_that_is_switched_off_is_not_a_source_that_is_down(
    tmp_path,
) -> None:
    """The distinction the column exists for, and who writes which verdict.

    **Off is a decision and down is a verdict**, and they arrive by different
    roads now.  Which sources the operator switched off used to be read off the
    config when the store was built; it comes as a *declaration* instead — the
    plugin that owns the section states it, and its rows carry `status:
    disabled` — which is the one status a merge writes from the row rather than
    from the runtime.  Nothing about the runtime can overwrite it: `error` is
    the word for a source that is not answering, and a switched-off one is not
    answering because nobody asked it to.
    """
    store = store_at(tmp_path)
    merge(store, "filesystem", "mcp", [tool("filesystem__read")])
    assert rows_in(store)[0][1] == "enabled", "a source that answered is usable"

    # The switch: the row says so itself, which is the only way it arrives.
    merge(
        store,
        "filesystem",
        "mcp",
        [{**tool("filesystem__read"), "status": STATUS_DISABLED}],
    )
    assert rows_in(store)[0][1] == STATUS_DISABLED

    # And the runtime cannot talk it back on — off is not a connection state.
    store.set_source_state("filesystem", STATUS_ERROR)
    assert rows_in(store)[0][1] == STATUS_DISABLED

    # The way back is the operator's, through the same door: a declaration that
    # no longer says `disabled`.
    merge(store, "filesystem", "mcp", [tool("filesystem__read")])
    assert rows_in(store)[0][1] == "enabled"


def test_the_boot_pass_counts_what_it_forgot(tmp_path) -> None:
    """`reset` answers with what it removed, which is what a log line reads.

    A caller that has read the config and found no sources says so with an
    **empty set**, so every stored row is one the config cannot speak for — and
    a run that changes nothing, because nothing had been stored yet, says so
    rather than reporting work it did not do.
    """
    path = tmp_path / "tools.db"
    store = ToolStore(path, threshold=100, known=frozenset())
    assert store.reset() == {"forgotten": 0}

    merge(store, "arxiv", "mcp", [tool("arxiv__search"), tool("arxiv__other")])
    assert store.reset() == {"forgotten": 2}
    assert store.reset() == {"forgotten": 0}, "already gone"


def test_a_store_told_nothing_forgets_nothing_even_when_asked(tmp_path) -> None:
    """The other caller, and the method has to keep the distinction too.

    `known=None` is "nobody said which sources the config carries", which is not
    the empty set however many times the pass is asked for.  It used to be
    collapsed by `self.known or frozenset()`, so a caller that constructed a
    store without the argument and then called `reset` deleted the catalogue —
    the destructive case `ToolStore.__init__` declines to run, reached through
    the method it declines to run it with (SDD Appendix C).
    """
    path = tmp_path / "tools.db"
    told = ToolStore(path, threshold=100, known={"arxiv"})
    merge(told, "arxiv", "mcp", [tool("arxiv__search")])

    untold = ToolStore(path, threshold=100)
    assert untold.reset() == {"forgotten": 0}
    assert [row[0] for row in rows_in(untold)] == ["arxiv__search"]


def test_a_verdict_keeps_the_rows_and_a_removal_does_not(tmp_path) -> None:
    """The two answers to "its entry is gone", and they are not the same one.

    `set_source_state` is about a source that is *there*: a server that is down,
    or an entry the operator switched off.  Both keep their rows, because those
    tools are wanted back the moment it answers, and the row is what the model
    is handed then.  A source the config has dropped has nothing to come back
    to, so `forget_source` takes it out of the catalogue — rows, keyword
    document and vectors together, or a search keeps ranking a tool whose name
    resolves to nothing.
    """
    store = store_at(tmp_path)
    merge(store, "down", "mcp", [tool("down__thing")])
    merge(store, "gone", "mcp", [tool("gone__thing")])

    store.set_source_state("down", STATUS_ERROR)
    assert rows_in(store) == [
        ("down__thing", STATUS_ERROR, "unloaded"),
        ("gone__thing", "enabled", "unloaded"),
    ], "a verdict is said about rows that stay"

    assert store.forget_source("gone") == ["gone__thing"]
    assert rows_in(store) == [("down__thing", STATUS_ERROR, "unloaded")]
    assert store.forget_source("gone") == [], "nothing left to forget"


# --- the gate -----------------------------------------------------------------


def test_the_gate_answers_with_loaded_tools_of_live_sources(tmp_path) -> None:
    """Three conditions, and each of them is somebody else's fact.

    `load_status` is the model's decision, `source_id` is liveness — which only
    the hub can know, because it holds the connections — and the category is
    what makes a row a function tool at all.  A tool that is merely *known* is
    not injected: discovery never puts anything in front of a model by itself.
    """
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool("arxiv__search"), tool("arxiv__other")])
    assert store.injectable(["arxiv"])["tools"] == []

    store.set_load("arxiv__search", LOADED)
    injected = [row["name"] for row in store.injectable(["arxiv"])["tools"]]
    assert injected == ["arxiv__search"]

    # A source that is not live contributes nothing, however loaded it is.
    assert store.injectable(["ours"])["tools"] == []


def test_the_count_of_what_the_model_holds_is_gated_on_liveness(tmp_path) -> None:
    """Two numbers per source, and only one of them is about now.

    `tools` is what the source last offered — a row on disk, and the reason a
    dead server does not look like an empty one.  `loaded` says the model is
    *holding* those tools, and a load is a decision the model made that outlives
    the connection: a server that has stopped answering leaves every row saying
    `loaded` while the gate hands none of them over.  So the count is taken
    against the live set, which is the caller's to say for the reason
    `injectable` gives — and without it this is the one number `servers()`
    reports that can contradict `list_tools`.
    """
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool("arxiv__search"), tool("arxiv__other")])
    store.set_load("arxiv__search", LOADED)

    assert store.source_counts(["arxiv"]) == {"arxiv": {"tools": 2, "loaded": 1}}
    assert store.source_counts(["ours"]) == {"arxiv": {"tools": 2, "loaded": 0}}
    assert store.source_counts([]) == {"arxiv": {"tools": 2, "loaded": 0}}


def test_the_catalogue_s_total_counts_every_category_and_every_health(
    tmp_path,
) -> None:
    """The status bar's number is the size of the file, not the model's list.

    Three facts are outside it and each is somebody else's question: a skill and
    a CLI entry are rows with no connection behind them, a source that is down
    keeps its rows on purpose, and a load moves a row *within* the set rather
    than out of it.  So the total is larger than `source_counts`' sum by exactly
    the two documents, and nothing about loading or health moves it.
    """
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool("arxiv__search"), tool("arxiv__other")])
    merge(store, "skills", "skill", [tool("skill:browser")])
    merge(store, "cli", "cli", [tool("cli:yt-dlp")])

    assert store.count() == 4
    store.set_load("arxiv__search", LOADED)
    assert store.count() == 4, "loading moves a row within the set"
    store.set_source_state("arxiv", STATUS_ERROR)
    assert store.count() == 4, "a down source keeps its rows on purpose"

    # The other number, for contrast: `servers()` reports the model-facing rows.
    assert sum(one["tools"] for one in store.source_counts([]).values()) == 2


def test_a_harness_tool_is_injected_only_by_name(tmp_path) -> None:
    """A name beginning with `_` is the machinery's, and the gate keeps it back.

    The catalogue holds its row either way — it is a tool like everything else,
    with a state and a source — so the *gate* is what decides, and the
    convention is a name rather than a column: what makes a tool the harness's
    is who calls it, and that belongs on the thing itself.

    **The exceptions are the harness pairs, and they are by name and not by
    shape.**  Each is recorded in the conversation as a tool pair — the trim, and
    the message a running turn is handed — so the model reads both names in its
    own history; a tool the model can read there but not call would be
    inconsistent with itself, and the name has to be declared for the backends
    to take the pair at all.  Any other underscore name stays
    out — which is what the second half of this asserts, and it is the half that
    keeps the convention from eroding into "names the hub happens to like".
    """
    store = store_at(
        tmp_path, autoload=("func_tool_unload", "_check_new_input", "tool_search")
    )
    merge(
        store,
        "toolhub",
        "plugin",
        [
            tool("func_tool_unload"),
            tool("_check_new_input"),
            tool("_func_something_new"),
            tool("tool_search"),
        ],
    )

    injected = [row["name"] for row in store.injectable(["toolhub"])["tools"]]
    assert injected == ["_check_new_input", "func_tool_unload", "tool_search"]


def test_a_policy_tool_is_injected_only_for_the_kind_that_names_it(tmp_path) -> None:
    """**The kind owns its harness pair, so only its policy opens the gate.**

    `_context_rebuild` and `_context_compact` are written as tool pairs by the
    `dual_granularity` kind; a different kind names its own tools.  The fixed
    base (`_check_new_input`) stays visible to every kind, and the selected
    policy's `model_visible_tools()` is passed in as `visible` — without it the
    kind's own pair stays out of the model's list, which is the bug this gate
    exists to prevent.
    """
    store = store_at(tmp_path, autoload=("_check_new_input",))
    merge(
        store,
        "agent",
        "plugin",
        [tool("_check_new_input"), tool("_context_rebuild"), tool("_other_kind")],
    )
    store.set_load("_context_rebuild", LOADED)
    store.set_load("_other_kind", LOADED)

    plain = [row["name"] for row in store.injectable(["agent"])["tools"]]
    assert plain == ["_check_new_input"]

    visible = ("_context_rebuild",)
    injected = [
        row["name"] for row in store.injectable(["agent"], visible)["tools"]
    ]
    assert injected == ["_check_new_input", "_context_rebuild"]


def test_a_document_row_is_findable_and_never_injected(tmp_path) -> None:
    """A skill and a `cli:` entry are rows, and they are not tools.

    Both halves are the point.  The row exists so `tool_search` can reach a
    playbook or a command the model would otherwise have to know the name of —
    and it carries no load state (`n/a`), which is also what keeps it out of the
    model's list: the gate is the function categories, so a row can be findable
    without being callable.  Nothing is connected to either family, so nothing
    could be "loaded" and nothing can be down.
    """
    store = store_at(tmp_path)
    merge(
        store,
        "skills",
        "skill",
        [tool("skill:browser-harness", "Drive a browser.", schema="# Browser")],
    )
    merge(
        store,
        "cli",
        "cli",
        [tool("cli:yt-dlp", "Download video.", schema="yt-dlp")],
    )

    assert rows_in(store) == [
        ("cli:yt-dlp", "enabled", "n/a"),
        ("skill:browser-harness", "enabled", "n/a"),
    ]
    assert store.injectable(["skills", "cli"])["tools"] == []
    assert merge(store, "cli", "cli", [])["purged"] == ["cli:yt-dlp"]


def test_a_document_row_carries_its_own_verdict(tmp_path) -> None:
    """The one family whose status comes from its source rather than from a link.

    Every other row's status is the *runtime's*, because whether a server is up
    is not something a config can say — and the merge re-enables what an older
    config switched off, since a merge only runs for a source that answered.
    For these two there is no link to answer, so the mirror is the authority:
    a `cli:` entry with `enabled: false` is `disabled`, and a `SKILL.md` that
    cannot be read is `error`.

    **And a re-merge must not undo it** — the mirror runs again before every
    search, so "re-enable what the config switched off" would flip this row
    back on several times a minute.
    """
    store = store_at(tmp_path)
    off = {
        "name": "cli:iflow",
        "description": "Switched off.",
        "remote_name": "iflow",
        "schema": "iflow",
        "status": "disabled",
    }
    unreadable = {
        "name": "skill:broken",
        "description": "",
        "remote_name": "broken",
        "schema": "",
        "status": "error",
    }
    merge(store, "cli", "cli", [off])
    merge(store, "skills", "skill", [unreadable])

    assert rows_in(store) == [
        ("cli:iflow", "disabled", "n/a"),
        ("skill:broken", "error", "n/a"),
    ]
    merge(store, "cli", "cli", [off])
    merge(store, "skills", "skill", [unreadable])
    assert rows_in(store) == [
        ("cli:iflow", "disabled", "n/a"),
        ("skill:broken", "error", "n/a"),
    ], "a mirror does not reconnect a document"


def test_the_autoload_list_decides_which_tools_start_loaded(tmp_path) -> None:
    """A name on the list starts loaded, whoever offers it; everything else waits.

    **A plugin's tools are no longer loaded because they are a plugin's.**  The
    old rule seeded every row of ours loaded, which was right while a plugin had
    a handful of tools and wrong once it had dozens: the model carried all of
    them in every request whether it called them or not.  What starts loaded is
    now one list of names — a plugin's bare name or somebody else's
    `{server}__{tool}` — and it is the same list the budget protects.
    """
    store = store_at(tmp_path, autoload=("turn_list", "serper__search"))
    merge(store, "context", "plugin", [tool("turn_list"), tool("turn_search")])
    merge(store, "serper", "mcp", [tool("serper__search")])
    merge(store, "arxiv", "mcp", [tool("arxiv__search")])

    assert rows_in(store) == [
        ("arxiv__search", "enabled", UNLOADED),
        ("serper__search", "enabled", LOADED),
        ("turn_list", "enabled", LOADED),
        ("turn_search", "enabled", UNLOADED),
    ]


def test_a_name_the_new_list_drops_keeps_the_state_it_had(tmp_path) -> None:
    """**Leaving the list stops protection, not loading.**

    The loaded set is the model's once the list has seeded it; an edit that
    removes a name must not take a tool out of the model's list behind its back.
    What the edit changes is the budget and the model's own unload: the name
    stops being kept from eviction and stops being refused to
    `func_tool_unload`.  It stays loaded until one of those two moves it.

    A merge never touches a load state, so only this boot pass could have
    unloaded the rows — and it deliberately does not, whoever owns them.
    """
    path = tmp_path / "tools.db"
    first = ToolStore(
        path,
        threshold=100,
        autoload=("turn_list", "turn_search", "cabinet_search"),
        known={"context", "serper"},
    )
    merge(
        first,
        "context",
        "plugin",
        [tool("turn_list"), tool("turn_search"), tool("cabinet_search")],
    )
    merge(first, "serper", "mcp", [tool("serper__search")])
    # Somebody else's tool the model loaded itself; the next list does not name
    # it either, and it is left alone for the same reason.
    first.set_load("serper__search", LOADED)

    second = ToolStore(
        path,
        threshold=100,
        autoload=("turn_list",),
        known={"context", "serper"},
    )

    loaded = {name: state for name, _, state in rows_in(second)}
    assert loaded == {
        "turn_list": LOADED,
        "turn_search": LOADED,
        "cabinet_search": LOADED,
        "serper__search": LOADED,
    }, "an edit does not unload; only the budget or the model does"


def test_a_name_on_the_list_is_loaded_again_at_the_next_start(tmp_path) -> None:
    """The boot pass loads what the list names; that is the move it exists for.

    **A name the model unloaded in an earlier session must come back.**  The
    test above starts with every name already loaded and proves the other half
    — that an edit does not unload — so this is the half that could silently
    stop working: a parameter order that put `UNLOADED` among the name
    placeholders turns the load pass into a no-op, and the restart leaves the
    name unloaded with the next `list_tools` simply not carrying it.
    """
    path = tmp_path / "tools.db"
    first = ToolStore(
        path,
        threshold=100,
        autoload=("turn_list",),
        known={"context"},
    )
    merge(first, "context", "plugin", [tool("turn_list"), tool("turn_search")])
    first.set_load("turn_list", UNLOADED)

    second = ToolStore(
        path,
        threshold=100,
        autoload=("turn_list",),
        known={"context"},
    )

    loaded = {name: state for name, _, state in rows_in(second)}
    assert loaded["turn_list"] == LOADED, "the list is the baseline every start"
    assert loaded["turn_search"] == UNLOADED


def test_a_reconnect_never_touches_what_the_model_decided(tmp_path) -> None:
    """The one column in this file that is not derived from anything.

    Every other column can be rebuilt by asking the servers again; a load cannot
    be, which is why a merge writes the seed on a *new* row and nothing at all
    on a row that already exists.
    """
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool("arxiv__search")])
    store.set_load("arxiv__search", LOADED)

    merge(store, "arxiv", "mcp", [tool("arxiv__search", "A new description.")])
    assert rows_in(store)[0][2] == LOADED


# --- loading and the budget ---------------------------------------------------


def test_loading_refuses_for_a_reason_and_not_with_a_shrug(tmp_path) -> None:
    """Each refusal is a different thing to do about it, so each has its own word.

    A store answers with the *fact*; the sentence a model reads is built by the
    hub.  Two of these are the owner's state rather than the row's, and the
    order they are asked in matters: a tool can be loaded *and* unusable, and
    "already loaded" there would be a lie the model can see through.
    """
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool("arxiv__search")])
    # The switch is a row's own status, which is how it arrives now: the section
    # it was written in belongs to a plugin, so the plugin states the verdict and
    # the merge writes it.
    merge(
        store,
        "filesystem",
        "mcp",
        [{**tool("filesystem__read"), "status": STATUS_DISABLED}],
    )
    merge(store, "skills", "skill", [tool("skill:browser")])
    store.set_source_state("arxiv", STATUS_ERROR)

    assert store.set_load("nothing", LOADED)["outcome"] == "unknown"
    assert store.set_load("skill:browser", LOADED)["outcome"] == "no_load_state"
    assert store.set_load("filesystem__read", LOADED)["outcome"] == "disabled"
    assert store.set_load("arxiv__search", LOADED)["outcome"] == "error"
    assert store.set_load("arxiv__search", "unloaded")["outcome"] == "already"
    assert store.set_load("nothing", "unloaded")["outcome"] == "unknown"


def stamp(store: ToolStore, name: str, when: str) -> None:
    """Set one row's recency by hand — both stamps, to the same moment.

    The budget orders by the newer of `last_loaded` and `last_used`, and both
    are written by the clock `slife2.helpers.clock` owns — which is second-precision on
    purpose, so three tools loaded in one call share a stamp and the order falls
    back to the name.  A test about the *ordering* therefore has to say what the
    stamps are, exactly as a test about a window has to say what the timestamps
    are.

    Both, because that is the honest shape of a row in a test: a tool that was
    loaded and called at one moment has one moment in it.  What the two stamps
    are *for* — a call against a load — needs them apart, and that is
    `called` and `stamps`.
    """
    with sqlite3.connect(store.path) as connection:
        connection.execute(
            "UPDATE tool SET last_loaded = ?, last_used = ? WHERE name = ?",
            (when, when, name),
        )


def called(store: ToolStore, name: str, when: str) -> None:
    """Say when the model last called one row, leaving its load stamp alone.

    `stamp` sets both stamps, which is what an ordering test wants; this is the
    one test that needs them apart, because "a call outranks a load that came
    after it" is not a sentence either stamp can state by itself.
    """
    with sqlite3.connect(store.path) as connection:
        connection.execute("UPDATE tool SET last_used = ? WHERE name = ?", (when, name))


def stamps(store: ToolStore, name: str) -> tuple[str, str]:
    """One row's two recency stamps, `(last_loaded, last_used)`."""
    with sqlite3.connect(store.path) as connection:
        row = connection.execute(
            "SELECT last_loaded, last_used FROM tool WHERE name = ?", (name,)
        ).fetchone()
    return (str(row[0]), str(row[1])) if row else ("", "")


def test_the_budget_takes_the_least_recently_used_and_spares_the_list(tmp_path) -> None:
    """The names on `tool_schema.tool_load.autoload` are the only ones the budget may not take.

    **A plugin's tools used to be exempt by category**, which is what made the
    budget unable to meet its own cap once the plugins grew: the count included
    every one of them and no trim could reduce it.  The protection is now the
    operator's list, by name, and a plugin's tool outside it is an ordinary
    candidate — while a listed tool of somebody else's is untouchable.
    """
    store = store_at(tmp_path, threshold=4, autoload=("turn_list", "serper__search"))
    merge(store, "ours", "plugin", [tool("turn_list"), tool("cabinet_search")])
    merge(store, "serper", "mcp", [tool("serper__search")])
    merge(
        store,
        "arxiv",
        "mcp",
        [tool("arxiv__old"), tool("arxiv__new"), tool("arxiv__also")],
    )
    for name in ("cabinet_search", "arxiv__old", "arxiv__new", "arxiv__also"):
        store.set_load(name, LOADED)
    stamp(store, "cabinet_search", "2025-12-31T00:00:00+00:00")
    stamp(store, "arxiv__old", "2026-01-01T00:00:00+00:00")
    stamp(store, "arxiv__also", "2026-01-02T00:00:00+00:00")
    stamp(store, "arxiv__new", "2026-01-03T00:00:00+00:00")

    taken = store.evict(["ours", "serper", "arxiv"])

    assert taken == ["cabinet_search", "arxiv__old"], "the oldest two, and only those"
    loaded = {row[0]: row[2] for row in rows_in(store)}
    assert loaded["turn_list"] == LOADED, "on the list, so the budget cannot take it"
    assert loaded["serper__search"] == LOADED, "somebody else's, but on the list too"


def test_the_budget_counts_what_the_model_is_holding(tmp_path) -> None:
    """A source that is down cannot absorb it by being counted and not injected.

    The count and the victim query are the same predicate, so a tool whose
    server has stopped answering — or one the config switched off — is neither a
    reason to trim nor something a trim can take.
    """
    store = store_at(tmp_path, threshold=1)
    merge(store, "arxiv", "mcp", [tool("arxiv__a"), tool("arxiv__b")])
    for name in ("arxiv__a", "arxiv__b"):
        store.set_load(name, LOADED)

    assert store.evict(["elsewhere"]) == [], "not what the model is holding"

    # And within what it *is* holding, recency is what decides.
    stamp(store, "arxiv__a", "2026-01-01T00:00:00+00:00")
    stamp(store, "arxiv__b", "2026-01-02T00:00:00+00:00")
    assert store.evict(["arxiv"]) == ["arxiv__a"]


def test_a_call_outranks_a_load_that_came_after_it(tmp_path) -> None:
    """The reason there are two stamps and not one.

    Both rows were loaded, `arxiv__b` after `arxiv__a`, and then the model
    *called* `a`.  Ordering by the load alone takes the tool it is working with
    and keeps the one it has only read the name of.
    """
    store = store_at(tmp_path, threshold=1)
    merge(store, "arxiv", "mcp", [tool("arxiv__a"), tool("arxiv__b")])
    for name in ("arxiv__a", "arxiv__b"):
        store.set_load(name, LOADED)
    stamp(store, "arxiv__a", "2026-01-01T00:00:00+00:00")
    stamp(store, "arxiv__b", "2026-01-02T00:00:00+00:00")
    called(store, "arxiv__a", "2026-01-03T00:00:00+00:00")

    assert store.evict(["arxiv"]) == ["arxiv__b"], "the one it has not called"


def test_a_reload_outranks_a_call_that_came_before_it(tmp_path) -> None:
    """The newer stamp wins, whichever kind it is — which is why it is `MAX`.

    `arxiv__again` was called once, long ago, and then loaded again; `other` has
    been in the list since and has never been called.  Ordering by the call
    alone would take the tool the model asked for a moment ago; the newer of the
    two takes the one nothing has happened to since it arrived.
    """
    store = store_at(tmp_path, threshold=1)
    merge(store, "arxiv", "mcp", [tool("arxiv__again"), tool("arxiv__other")])
    for name in ("arxiv__again", "arxiv__other"):
        store.set_load(name, LOADED)
    stamp(store, "arxiv__again", "2026-01-05T00:00:00+00:00")
    called(store, "arxiv__again", "2026-01-01T00:00:00+00:00")
    stamp(store, "arxiv__other", "2026-01-03T00:00:00+00:00")

    assert store.evict(["arxiv"]) == ["arxiv__other"]


def test_a_call_is_recorded_even_for_a_row_the_model_is_not_holding(
    tmp_path,
) -> None:
    """A name found with `tool_search` can be called without being loaded.

    The call is evidence about the tool, so it is written down wherever the row
    is — and it is harmless there, because what the ordering reads is the newer
    of the two stamps, and a row that is loaded later refreshes its load stamp.
    """
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool("arxiv__a")])
    assert stamps(store, "arxiv__a") == ("", ""), "not loaded, never called"

    assert store.touch("arxiv__a") == 1
    assert stamps(store, "arxiv__a")[1] != "", "the call is what was recorded"
    assert store.touch("nothing") == 0, "a name with no row is not an error"


# --- both legs ------------------------------------------------------------------


def test_a_tool_is_found_by_its_words_and_by_what_it_is_about(tmp_path) -> None:
    """Two legs, one fusion — the same shape the turn store's search has.

    `bm25` over the text a tool is described by, a cosine distance over a vector
    of the same text, fused by rank because the two scores are not on one scale.
    Ranks and not sets, which is what these assertions are: a KNN answers with
    its k nearest whatever the distance, so a search returns rows no leg would
    have chosen and the *ordering* is the answer.
    """
    store = store_at(tmp_path)
    merge(
        store,
        "browser",
        "mcp",
        [tool("browser__open", "工具测试浏览器 — open a page and take a screenshot.")],
    )
    merge(store, "arxiv", "mcp", [tool("arxiv__search", "Find papers by keyword.")])

    keyword = asyncio.run(store.search(keywords=["screenshot"], embedder=EMBEDDER))
    assert keyword["results"][0]["name"] == "browser__open", (
        "the only row whose text holds the word"
    )

    # The stub's vocabulary is the four words it counts, and only one row's
    # document holds `测试` — so this is the semantic leg answering.
    semantic = asyncio.run(store.search(sentences=["测试"], embedder=EMBEDDER))
    assert semantic["results"][0]["name"] == "browser__open"
    # **A similarity and not a distance**, which the value pins because the two
    # scales run opposite ways: the row's document holds two of the stub's words
    # (`工具测试`) and the query one, so the cosine is 1/sqrt(2) ≈ 0.71 and a
    # cosine distance would be 0.29.  The number is printed in a search result a
    # model reads and handed to nothing that gates on it here, but the turn store
    # converts its own (`decisions.gate` keeps what is *above* the floor) — so
    # one store returning a distance is one store whose numbers mean the other
    # thing.
    assert semantic["results"][0]["similarity"] == pytest.approx(1 / 2**0.5, abs=0.02)


def test_a_blank_keyword_list_does_not_throw_away_the_sentence(tmp_path) -> None:
    """**One leg having no term is not the other being absent.**

    `keywords: [""]` is a non-empty sequence with no search term in it, so the
    keyword leg is absent while the meaning leg is not.  Reading the list as
    "there is a keyword leg" raised `EmptyQuery` out of `match_expression` and
    the sentence never ran — the cabinet's search already answers this way, and
    the catalogue now does too.  With no sentence beside it there is nothing to
    search with, and the refusal stands.
    """
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool("arxiv__search", "Find papers by keyword.")])

    found = asyncio.run(
        store.search(keywords=[""], sentences=["papers"], embedder=EMBEDDER)
    )
    assert [row["name"] for row in found["results"]] == ["arxiv__search"]
    with pytest.raises(textindex.EmptyQuery):
        asyncio.run(store.search(keywords=[""], embedder=EMBEDDER))


def test_a_recorded_vector_index_that_lost_its_table_is_refused(tmp_path) -> None:
    """**A recorded index and a recorded identity are one fact.**

    The table and its identity are written in one transaction, so a store that
    records an index and has no table lost it outside a rebuild.  Answering that
    search keyword-only is a failure read as a verdict; an *unrecorded* index is
    the honest empty meaning leg, and this test pins the difference.
    """
    store = store_at(tmp_path)
    merge(store, "browser", "mcp", [tool("browser__open", "open a page")])
    with connection_to(store.path) as connection:
        connection.execute("DROP TABLE tool_vec")

    with pytest.raises(RuntimeError, match="records a vector index"):
        asyncio.run(store.search(sentences=["open"], embedder=EMBEDDER))

    # With the identity gone the same absence is a corpus nobody has indexed,
    # and the search answers instead of failing — the keyword leg still answers,
    # and `_meaning_of` has no table to read and contributes nothing.
    with connection_to(store.path) as connection:
        connection.execute("DELETE FROM meta WHERE key = 'vector_identity'")
    # Keywords-only still answers, and says the meaning leg was never built;
    # a sentence would be a question nothing can answer.
    answer = asyncio.run(store.search(keywords=["open"], embedder=EMBEDDER))
    assert [row["name"] for row in answer["results"]] == ["browser__open"]
    assert answer["meaning"] == "not_indexed"
    with pytest.raises(RuntimeError, match="semantic index is not built"):
        asyncio.run(store.search(sentences=["open"], embedder=EMBEDDER))


def test_unloaded_only_means_not_in_the_list_and_keeps_the_document_families(
    tmp_path,
) -> None:
    """**The filter is `!= loaded`, not `== unloaded`.**

    A skill and a CLI entry have no load state (`n/a`) and are never in the
    model's list, so a caller asking for what it does not hold must still be
    shown them.  The equality spelling would return neither, silently — the two
    families are exactly what the filter is for.
    """
    store = store_at(tmp_path)
    merge(
        store,
        "ours",
        "plugin",
        [
            tool("ours__held", "Shared word."),
            tool("ours__waiting", "Shared word."),
        ],
    )
    merge(store, "skills", "skill", [tool("skill:alpha", "Shared word.")])
    merge(store, "cli", "cli", [tool("cli:alpha", "Shared word.")])
    store.set_load("ours__held", LOADED)

    everything = asyncio.run(store.search(keywords=["shared"], embedder=EMBEDDER))
    only = asyncio.run(
        store.search(keywords=["shared"], embedder=EMBEDDER, unloaded_only=True)
    )

    all_names = {row["name"] for row in everything["results"]}
    only_names = {row["name"] for row in only["results"]}
    assert {"ours__held", "ours__waiting", "skill:alpha", "cli:alpha"} <= all_names
    assert "ours__held" not in only_names, "a tool already in the list is hidden"
    assert {"ours__waiting", "skill:alpha", "cli:alpha"} <= only_names


def test_unloaded_only_filters_inside_the_semantic_leg(tmp_path) -> None:
    """**The filter is part of the KNN, so its chunks take no place.**

    `unloaded_only` is in the keyword leg's SQL and in `rows_in_order`, and a
    `vec0` KNN cannot filter a column.  Filtering its answer afterwards let
    every chunk of a loaded tool spend one of the `k` places and drop out, so
    a sentences-only search whose nearest chunks all belonged to loaded tools
    came back with an empty page — a confident "nothing matches" — although
    unloaded tools existed beyond them.  The rowid restriction keeps the
    chunks of rejected rows out of the ranking entirely.
    """
    store = store_at(tmp_path)
    # Paragraphs, so every chunk of the long document carries the query's word
    # and the loaded tools are the strictly nearest ones; a single paragraph
    # would be packed into fewer, unevenly-similar chunks.
    loaded = "\n\n".join(["工具 工具 工具"] * 400)
    merge(
        store,
        "ours",
        "plugin",
        [tool("ours__held", loaded), tool("ours__held2", loaded)],
    )
    merge(store, "other", "plugin", [tool("ours__free", "trump")])
    store.set_load("ours__held", LOADED)
    store.set_load("ours__held2", LOADED)

    page = asyncio.run(
        store.search(sentences=["工具"], embedder=EMBEDDER, limit=1, unloaded_only=True)
    )

    assert [row["name"] for row in page["results"]] == ["ours__free"]


def test_a_filtered_search_stays_under_the_knn_ceiling(tmp_path) -> None:
    """**`k` is a multiple of the page, not the page plus the rejected corpus.**

    `sqlite-vec` refuses a `k` above 4096.  Widening the semantic leg by every
    chunk its filters rejected grew with the corpus, so a filtered sentences
    search over a large index raised instead of answering.  The rejected
    chunks are kept out of the KNN's ranking, so `k` stays bounded by the page.
    """
    import sqlite_vec

    store = store_at(tmp_path)
    merge(
        store,
        "ours",
        "plugin",
        [tool("ours__held", "工具")],
    )
    merge(store, "other", "plugin", [tool("ours__free", "trump")])
    store.set_load("ours__held", LOADED)
    # More chunks than the extension's ceiling, on the row the filter rejects.
    with store._connect(write=True) as connection:
        for index in range(4097):
            row = connection.execute(
                "INSERT INTO tool_chunk (name, chunk_index) VALUES ('ours__held', ?)",
                (100 + index,),
            )
            connection.execute(
                "INSERT INTO tool_vec (rowid, embedding) VALUES (?, ?)",
                (
                    row.lastrowid,
                    sqlite_vec.serialize_float32([1.0, 0.0, 0.0, 0.0, 0.0]),
                ),
            )

    page = asyncio.run(
        store.search(sentences=["工具"], embedder=EMBEDDER, limit=1, unloaded_only=True)
    )

    assert [row["name"] for row in page["results"]] == ["ours__free"]


def test_the_keyword_index_is_rebuilt_when_its_field_list_moves(tmp_path) -> None:
    """**A column added to the index is a shape change, not a rules change.**

    The live FTS5 table from an older build has fewer columns, and an insert
    built from the current list fails on it — so `_sync_text_index` drops and
    recreates the table when its stamp moves, rather than `DELETE`ing rows and
    putting them back into a table that cannot hold them.  The stamp here is the
    one the previous build wrote.
    """
    store = store_at(tmp_path)
    merge(
        store,
        "cabinet",
        "plugin",
        [tool("moon_phase", "Report something.")],
    )
    with sqlite3.connect(store.path) as connection:
        connection.execute("DROP TABLE tool_fts")
        connection.execute(
            "CREATE VIRTUAL TABLE tool_fts USING fts5("
            "name, description, category, source_id, "
            f"{textindex.FTS_TOKENIZE})"
        )
        connection.execute(
            "INSERT INTO tool_fts(rowid, name, description, category, source_id)"
            " SELECT rowid, name, description, category, source_id FROM tool"
        )
        connection.execute(
            "UPDATE meta SET value = ? WHERE key = 'text_version'",
            (textindex.RULES_VERSION,),
        )

    asyncio.run(store.sync_indexes(EMBEDDER))
    keyword = asyncio.run(store.search(keywords=["moon"], embedder=EMBEDDER))

    assert keyword["results"][0]["name"] == "moon_phase"


def test_a_word_match_the_line_does_not_show_says_which_side_it_is_on(tmp_path) -> None:
    """`matched_in` names the column, and a hidden one is the case that needs it.

    The values are `line` and `rest`: the text the line prints, and everything
    else behind the line (a skill's playbook, a tool's parameters).  `rest` is
    the one that used to swallow the hidden column, and a reader sent to the
    parameters for a word that is in a skill's playbook looks in the wrong place.

    A row is indexed by five columns and a result line prints four of them, so a
    row can carry `matched your words` with nothing in the printed text to check
    it against — measured on the report's own call, `skill:browser-harness`
    matched `read`/`file` through the playbook that rides in its `schema` column
    while its description mentions neither.  A mark that cannot be checked is a
    mark the reader has to take on faith, so the answer says which side it is.

    The schema column is where this happens for a tool too — the parameters are
    printed nowhere — which is why the test needs no skill to make the point.
    """
    store = store_at(tmp_path)
    merge(
        store,
        "office",
        "mcp",
        [
            tool(
                "office__convert", "Transform a document.", schema='{"query": "工具"}'
            ),
            tool("office__other", "Transform a document."),
        ],
    )

    # A sentence as well as the words, because the words alone shortlist only the
    # rows they matched and the second row would not be on the page to check.
    answer = asyncio.run(
        store.search(keywords=["工具"], sentences=["a document"], embedder=EMBEDDER)
    )
    by_name = {row["name"]: row for row in answer["results"]}

    assert by_name["office__convert"]["matched_in"] == "rest", (
        "the word is in the parameters, which no line prints"
    )
    assert "matched_in" not in by_name["office__other"], "and a row the words missed"


def test_a_word_match_the_line_does_show_is_not_reported_as_hidden(tmp_path) -> None:
    """**`rest` has to mean the words are somewhere the line cannot show.**

    The field is rendered as `matched your words in its parameters`, so the scope
    it tests against has to be exactly the columns the line prints.  It was
    `{name description}` — but the line prints `category` and `source_id` too, so
    a row whose words are in *those* was reported `rest`, and the answer pointed
    at a column the words are not in.  That is the same uncheckable mark this
    field exists to prevent, one step along: a reader told the evidence is in the
    parameters looks there and finds nothing.

    Two rows under `mcp:github` in category `mcp`, with neither word in their
    name, description or schema, are found by `github` through `source_id` and by
    `mcp` through `category` — and both are `line` matches, because both of those
    columns are printed on the line.
    """
    store = store_at(tmp_path)
    merge(
        store,
        "mcp:github",
        "mcp",
        [tool("alpha__one", "Fetch a record."), tool("alpha__two", "Fetch a record.")],
    )

    for keyword in ("mcp", "github"):
        answer = asyncio.run(store.search(keywords=[keyword], embedder=EMBEDDER))
        by_name = {row["name"]: row for row in answer["results"]}
        assert by_name["alpha__one"]["matched_in"] == "line", (
            f"{keyword!r} is in a column the line prints"
        )
        assert by_name["alpha__two"]["matched_in"] == "line", (
            "and every row the word found, not only the first"
        )


def test_a_row_the_meaning_leg_never_saw_still_carries_its_number(tmp_path) -> None:
    """Every row on the page has a meaning number, including the ones words found.

    A row the keyword leg matched and the meaning leg did not return had no
    `similarity` key at all — so on a page of rows with a number, the row the
    caller named outright was the one carrying none, and read as the weakest
    thing there.  `ToolStore._meaning_of` measures those rows from the vectors the
    index holds.

    Nine rows hold the stub's `工具` and the tenth holds `计算`, so with `limit=2`
    the meaning leg's page is four rows wide (`_OVERFETCH`) and the row the
    *words* matched is outside it — which is the only way to build the case at
    all, since the words and the sentence have to point at different rows.
    """
    store = store_at(tmp_path)
    merge(
        store,
        "many",
        "mcp",
        [tool(f"many__{index}", "工具") for index in range(9)]
        + [tool("many__last", "计算")],
    )

    answer = asyncio.run(
        store.search(keywords=["计算"], sentences=["工具"], embedder=EMBEDDER, limit=2)
    )

    scores = {row["name"]: row.get("similarity") for row in answer["results"]}
    assert "many__last" in scores, "the row the words matched is on the page"
    for name, value in scores.items():
        assert isinstance(value, float), f"{name} came back with no number"


def test_lists_that_answer_different_questions_do_not_borrow_from_each_other() -> None:
    """Why the questions are *union*ed and the page sorted, not rank-fused.

    `fuse_ranked` sums `1/(k+rank)` over its lists, and that is right when they
    are one question asked twice: a row both legs found is evidence about *that*
    question.  Given two different questions it inverts the answer, and not
    marginally — a row present in both scores at least `1/(k+40) + 1/(k+40)`
    = 0.0200, where a row that is *first* in one of them scores `1/(k+1)`
    = 0.0164.  So `20`, second in both lists, is that sum's first answer.

    Nothing calls `fuse_ranked` with two questions — `ToolStore.search` fuses
    within a question and unions across them — so this test is the *reason* that
    is the shape, kept where somebody reaching for `fuse_ranked` on several
    sentences will meet it.
    """
    one, two, both = 10, 20, 30

    assert next(iter(fuse_ranked({"a": [one, both], "b": [two, both]})))[0] == both, (
        "the sum rewards agreeing across questions"
    )


def test_a_second_question_does_not_demote_what_the_first_one_found(tmp_path) -> None:
    """Another question is another chance, and costs the rows already found nothing.

    The promise a second entry in `sentences` makes, and the one the store broke:
    fused as if both questions were one, the first question's first answer came
    back *below* rows that were merely mediocre in both lists — `fetch` at tenth
    behind two chrome-devtools rows that neither question had ranked above
    thirtieth.

    The stub's vectors are orthogonal, so each question has exactly one row that
    is genuinely nearest and the other at zero.  The second row is merged second
    so that it carries the *higher* rowid, which is what the old tie-break —
    a tie at `1/61 + 1/62` each, settled by the larger id — handed the win to.
    """
    store = store_at(tmp_path)
    merge(store, "browser", "mcp", [tool("browser__tools", "工具")])
    merge(store, "arxiv", "mcp", [tool("arxiv__papers", "测试")])

    alone = asyncio.run(store.search(sentences=["工具"], embedder=EMBEDDER))
    together = asyncio.run(store.search(sentences=["工具", "测试"], embedder=EMBEDDER))

    assert alone["results"][0]["name"] == "browser__tools", "the first question"
    assert together["results"][0]["name"] == "browser__tools", (
        "and the second question did not displace it"
    )


def test_a_row_with_nothing_to_embed_is_still_found_by_keyword(tmp_path) -> None:
    """Absence is not a document to index or embed.

    A tool that declares no parameters is not thereby unfindable — the keyword
    leg reads its name and description — and it does not get a vector made of
    the word `n/a` either.
    """
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool("arxiv__search", "Find papers by keyword.")])

    found = asyncio.run(store.search(keywords=["keyword"], embedder=EMBEDDER))
    assert [row["name"] for row in found["results"]] == ["arxiv__search"]
    assert found["results"][0]["schema_bytes"] == 0
    # **And it has a number, which is what the words being a question buys.**
    # The routing used to live in `toolhub`, so this — a keyword-only call made
    # against the store — came back with the strongest evidence on the page
    # carrying no similarity at all, which is the state `_search_dict` says
    # cannot happen.
    assert "similarity" in found["results"][0], found["results"][0]


def test_a_listing_is_a_page_and_a_search_needs_something_to_look_for(
    tmp_path,
) -> None:
    """**No query is not no results, and the browse is its own question now.**

    "What is installed" and "what is switched off" are one listing with
    different filters: every row a filter keeps is equally the answer, so there
    is no ranking and the page's order is the only order.  A search that
    quietly browsed answered a question it was not asked, with the search's
    `limit` and none of a page's arithmetic — so a search with neither input is
    refused, and the page is here.
    """
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool("arxiv__search")])
    merge(
        store,
        "filesystem",
        "mcp",
        [{**tool("filesystem__read"), "status": STATUS_DISABLED}],
    )
    browsed = store.page()
    assert [row["name"] for row in browsed["tools"]] == [
        "arxiv__search",
        "filesystem__read",
    ]
    assert (browsed["total"], browsed["limit"], browsed["offset"]) == (
        2,
        DEFAULT_TOOL_PAGE,
        0,
    )

    off = store.page(status=STATUS_DISABLED)
    assert [row["name"] for row in off["tools"]] == ["filesystem__read"]
    assert off["tools"][0]["status"] == STATUS_DISABLED

    with pytest.raises(ValueError, match="needs a word or a sentence"):
        asyncio.run(store.search(embedder=EMBEDDER))


def test_a_page_says_how_much_is_behind_it(tmp_path) -> None:
    """**A cap announced, and an `offset` that resumes where this page stopped.**

    `total` is the whole answer under the filters, not the page's length, and
    the order is total — category, source, name, with the name being the
    primary key — so two pages cannot drop or repeat a row between them.
    """
    store = store_at(tmp_path)
    merge(
        store,
        "arxiv",
        "mcp",
        [tool("arxiv__search"), tool("arxiv__fetch")],
    )
    first = store.page(limit=1, offset=0)
    second = store.page(limit=1, offset=1)

    assert (first["total"], second["total"]) == (2, 2), "the whole count, twice"
    assert (first["limit"], first["offset"]) == (1, 0)
    assert (second["limit"], second["offset"]) == (1, 1)
    assert [first["tools"][0]["name"], second["tools"][0]["name"]] == [
        "arxiv__fetch",
        "arxiv__search",
    ], "category, source, then name — and the name is unique"


def test_a_page_counts_and_pages_one_snapshot(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A merge between the two statements used to split the page from `total`.

    The count and the page were separate autocommit reads.  A row committed
    between them appeared on the page but not in `total`, so a caller paging by
    `offset + len(tools) < total` either repeated or skipped a row — and the hub
    merges sources while it serves `tool_list`, so the two statements have a
    writer between them that is this system's own.  The turn store and the
    cabinet made their listings one read snapshot for the same reason.
    """
    store = store_at(tmp_path)
    with store._connect() as connection:
        connection.execute(
            "INSERT INTO tool (name, category, source_id, remote_name)"
            " VALUES (?, ?, ?, ?)",
            ("one", "mcp", "src", "one"),
        )
    real_connect = store._connect

    class Interleaving:
        def __init__(self) -> None:
            # `ToolStore._connect` is a context manager rather than the cabinet's
            # bare connection, so the entry has to be made here and the exit
            # delegated below.
            self._context = real_connect()
            self.connection = self._context.__enter__()
            self.injected = False

        def execute(self, sql: str, params=()):
            found = self.connection.execute(sql, params)
            if sql.startswith("SELECT COUNT") and not self.injected:
                self.injected = True
                other = connect_to(store.path)
                other.execute(
                    "INSERT INTO tool (name, category, source_id, remote_name)"
                    " VALUES (?, ?, ?, ?)",
                    ("two", "mcp", "src", "two"),
                )
                other.commit()
                other.close()
            return found

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self._context.__exit__(*exc)

    monkeypatch.setattr(store, "_connect", Interleaving)
    browsed = store.page()

    assert browsed["total"] == 1
    assert [row["name"] for row in browsed["tools"]] == ["one"]


def test_a_listing_calls_every_row_a_tool_and_carries_no_score(tmp_path) -> None:
    """A skill, a CLI entry and a plugin tool are the same rows here.

    The listing is the catalogue's answer, not the model's list: a document
    family has no load state and is still a row, and the fields are the ones a
    search result is read by minus the two that are a search's (`schema_bytes`
    and, for a search, `similarity`).
    """
    store = store_at(tmp_path)
    merge(store, "skills", "skill", [tool("skill:browser", "Drive a browser.")])
    merge(store, "cli", "cli", [tool("cli:yt-dlp", "Download a video.")])
    merge(store, "context", "plugin", [tool("turn_read", "Read a turn.")])

    found = store.page()
    assert found["total"] == 3, "every category, and every source"
    assert {row["category"] for row in found["tools"]} == {"skill", "cli", "plugin"}
    assert all("schema_bytes" not in row for row in found["tools"])
    assert all("similarity" not in row for row in found["tools"])


def test_the_catalogue_is_one_file_for_the_whole_data_directory(
    tmp_path, monkeypatch
) -> None:
    """Not one per agent, which is the difference from the turns.

    `--agent` partitions the turns and nothing else: the servers are shared, the
    hub is shared, and a tool one conversation loaded is one the next can call.
    Nothing about the path depends on who is asking — which is the whole of what
    "shared" means here.
    """
    from slife2.libs.host import paths

    monkeypatch.setenv(paths.DATA_ENV_VAR, str(tmp_path))
    # **One file, and not inside any agent's directory**: the catalogue is the
    # tool *set*, which every conversation is served from, so it sits beside the
    # agents rather than in one.
    assert paths.catalogue_db().name == "tools.db"
    assert paths.catalogue_db().parent == paths.agents_dir()


def test_a_keyword_search_narrows_by_its_filters(tmp_path) -> None:
    """**The path that raised.**  A search with words *and* a filter went
    through the keyword leg, which joined `tool_fts` to `tool`, and the filters
    name columns both tables declare (`category`, `source_id`) — so
    `tool_search(keywords=[...], category=...)` died with
    `OperationalError: ambiguous column name: category` while the browse, the
    meaning leg and the same call without a filter all worked.  A crash on the
    documented path, found by review rather than by a test: nothing had ever
    asked a keyword search to narrow.
    """
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool("arxiv__search", "Find papers.")])
    merge(store, "filesystem", "plugin", [tool("filesystem__read", "Read a file.")])

    by_category = asyncio.run(
        store.search(embedder=EMBEDDER, keywords=["papers"], category="mcp")
    )
    assert [row["name"] for row in by_category["results"]] == ["arxiv__search"]

    by_source = asyncio.run(
        store.search(embedder=EMBEDDER, keywords=["file"], source_id="filesystem")
    )
    assert [row["name"] for row in by_source["results"]] == ["filesystem__read"]

    # The filter narrows and never decides: a source nothing came from is an
    # empty page, not a wider one.
    nothing = asyncio.run(
        store.search(embedder=EMBEDDER, keywords=["papers"], source_id="nobody")
    )
    assert nothing["results"] == []


# --- the model's own code, as a callable category ----------------------------


def test_a_job_is_a_callable_row_with_a_load_state(tmp_path) -> None:
    """**A job is a function category, not a document one.**  The model wrote
    the code behind the row, but at the catalogue it behaves exactly like a
    tool from an external server: it can be loaded, injected and called.  Its
    row's `status` is still the source's own verdict, because a file that did
    not load is a fact about the file rather than about a connection."""
    store = store_at(tmp_path, autoload=("job__slugify",))
    merge(store, "job", "job", [tool("job__slugify", "Make a slug.")])

    assert rows_in(store) == [("job__slugify", STATUS_ENABLED, LOADED)]
    again = merge(store, "job", "job", [tool("job__slugify", "Make a slug.")])
    assert again["inserted"] == [] and again["updated"] == []
    held = store.injectable(["job"])
    assert [row["name"] for row in held["tools"]] == ["job__slugify"]


def test_a_job_that_did_not_load_keeps_its_row_and_cannot_be_injected(
    tmp_path,
) -> None:
    store = store_at(tmp_path)
    merge(
        store,
        "job",
        "job",
        [tool("job__broken", "broken: not loaded", status=STATUS_ERROR)],
    )

    assert rows_in(store) == [("job__broken", STATUS_ERROR, UNLOADED)]
    assert store.injectable(["job"])["tools"] == []


def test_a_page_with_no_size_is_the_default_page_not_one_row(tmp_path) -> None:
    """`limit <= 0` is "nobody said", and the answer is the default page.

    The browse used to hand-roll the window; `page_window` is the one rule
    every listing uses, and a caller that names no size must not get the
    smallest legal page (one row) — `DEFAULT_TOOL_PAGE` is the convention.
    """
    store = store_at(tmp_path)
    merge(store, "arxiv", "mcp", [tool(f"arxiv__t{i}") for i in range(25)])
    for asked in (0, -1):
        page = store.page(limit=asked)
        assert page["limit"] == DEFAULT_TOOL_PAGE
        assert len(page["tools"]) == DEFAULT_TOOL_PAGE
        assert page["total"] == 25
