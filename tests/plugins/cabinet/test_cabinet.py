"""`slife2-cabinet`: six kinds of row, a corpus of four, and the files beside it.

Driven over the in-memory transport with a stub embedder, so what is under test
is the cabinet itself: what a write lands on disk, what a search finds and what
it answers, and the four rules the cabinet keeps — a key is created once and
changed with an update, a file's bytes are never indexed, a path from a model
cannot leave the cabinet, and a write that cannot embed stores nothing.  A dump
and an image are stored here and addressed by the turn's markers; they are not
in the corpus, and the tests that used to search them now assert that they
cannot.

**Every tool here answers JSON**, which is what a model reads: a `payload` is one
call's parsed answer, an `ask` is the same call's raw text — the two the budget
test needs, since what a model is handed is the text and what it reads is the
fields in it.  A miss and a refusal both raise `ToolError`, so a test that used
to read a sentence reads it off the raised error instead — except a source
`file_save` could not store, which is answered in the call's `failed` part.
"""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx2
import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

from slife2.helpers.clock import at
from slife2.libs.harness.dumps import text_size
from slife2.libs.host.config import load
from slife2.libs.host.paths import agent_dir, data_dir
from slife2.libs.plugin.audience import conversation_meta, for_the_model
from slife2.libs.store import index as store_index
from slife2.libs.store.index import connect_to, connection_to, table_exists
from slife2.plugins.cabinet import server as cabinet_server
from slife2.plugins.cabinet import store as cabinet_store
from slife2.plugins.cabinet.server import (
    _binary_text,
    _head_encoding,
    build_server,
    category_for,
    unique_path,
)
from slife2.plugins.cabinet.store import (
    DIARY,
    DUMP,
    FILE,
    IMAGE,
    NOTE,
    REPLACE,
    REPORT,
    UPSERT,
    CabinetStore,
    index_path,
    slug,
    store_of,
)
from tests.fakes import FailingEmbedder, StubEmbedder, with_tool_result

pytestmark = pytest.mark.unit

#: The stub's vocabulary, so a semantic assertion is about the *cabinet* rather
#: than about a bag of words: text sharing no word with a query is orthogonal to
#: it, and a test that ignores that passes for the wrong reason.
WORD = "测试"
OTHER = "计算"


def cabinet() -> FastMCP:
    return build_server(load(), embedder=StubEmbedder())


async def ask(
    client: Client,
    tool: str,
    agent: str = "jack",
    subagent: str = "",
    **arguments: Any,
) -> str:
    """One tool call's answer as **text** — what a model is handed, byte for byte."""
    result = await client.call_tool(
        tool, arguments, meta=conversation_meta(agent, subagent) if agent else None
    )
    return "".join(getattr(block, "text", "") for block in result.content or [])


async def payload(
    client: Client,
    tool: str,
    agent: str = "jack",
    subagent: str = "",
    **arguments: Any,
) -> Any:
    """One tool call's answer as the JSON a model reads."""
    return json.loads(
        await ask(client, tool, agent=agent, subagent=subagent, **arguments)
    )


def keys(rows: list[dict[str, Any]]) -> list[str]:
    """The `key` of each row of a page or a result set, in the order it came back."""
    return [str(row["key"]) for row in rows]


def bag(agent: str = "jack") -> Path:
    """The agent's cabinet directory."""
    return agent_dir(agent) / "cabinet"


def store(agent: str = "jack") -> CabinetStore:
    return store_of(index_path(agent))


# --- the surface the model is given -------------------------------------------


@pytest.mark.asyncio
async def test_the_tools_are_the_models_except_the_ones_the_harness_calls() -> None:
    """Every tool carries the mark **except the harness's three**, and that is the rule.

    The mark is the whole of what keeps a tool out of the model's hands: the hub
    merges only marked tools into the catalogue, so an unmarked one has no row to
    be listed from, searched for, or routed to — which is why the harness reaches
    them **directly**, as peers.  `dump_save` keeps a tool output whole;
    `image_save` keeps a picture a turn carried; `image_source` resolves the
    `[Image:…]` key in that turn's row back to something `attach_image` can take.
    None of the three is a model's move.  There is no `list_sources` and no
    catalogue row: a cabinet is found through `cabinet_search`, over its own
    index.
    """
    async with Client(cabinet()) as client:
        listed = {tool.name: tool for tool in await client.list_tools()}

    harness = {"dump_save", "image_save", "image_source"}
    assert set(listed) == {
        "note_write",
        "note_read",
        "note_update",
        "note_remove",
        "note_list",
        "diary_write",
        "diary_read",
        "diary_update",
        "diary_remove",
        "diary_list",
        "file_save",
        "file_read",
        "file_grep",
        "file_remove",
        "file_list",
        "report_write",
        "report_read",
        "report_update",
        "report_remove",
        "report_list",
        "dump_read",
        "dump_grep",
        "dump_save",
        "image_save",
        "image_source",
        "cabinet_search",
        "cabinet_summarize",
    }
    offered = {name: tool for name, tool in listed.items() if name not in harness}
    assert all(for_the_model(tool.meta) for tool in offered.values())
    assert not any(for_the_model(listed[name].meta) for name in harness), (
        "the harness's, and nobody else's"
    )
    assert "list_sources" not in listed


@pytest.mark.asyncio
async def test_a_call_that_does_not_say_whose_it_is_gets_nowhere() -> None:
    """A shared process cannot guess the cabinet, so it refuses to.

    One cabinet per agent, and which agent is a fact only the caller has — so a
    call with no conversation id is **refused**, rather than answered with somebody
    else's diary or with a sentence a model reads as a result (the rule
    every other plugin of this kind states, for the same reason).
    """
    async with Client(cabinet()) as client:
        with pytest.raises(ToolError, match="did not say which conversation"):
            await ask(client, "note_list", agent="")


@pytest.mark.asyncio
async def test_the_kind_schema_states_the_four_documents() -> None:
    """The closed kind domain is in the schema, so a bad kind never reaches the body."""
    async with Client(cabinet()) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}

    assert tools["cabinet_search"].input_schema["properties"]["kind"]["enum"] == [
        "",
        "note",
        "diary",
        "file",
        "report",
    ]
    assert tools["cabinet_summarize"].input_schema["properties"]["kind"]["enum"] == [
        "note",
        "diary",
        "file",
        "report",
    ]


# --- notes: create, replace, delete -------------------------------------------


@pytest.mark.asyncio
async def test_a_body_that_cannot_be_encoded_is_normalised_before_anything_writes() -> (
    None
):
    """**The body is made storable before either copy is written.**

    A lone surrogate — the exact shape the project documents as an ordinary
    model answer (`index.storable`) — is one the file cannot encode and the
    keyword text would spell differently.  The U+FFFD the turn store writes is
    what both copies carry here, so the mirror and the index describe one text.
    """
    async with Client(cabinet()) as client:
        await payload(client, "note_write", subject="half", content="half \ud83d")
        read = await payload(client, "note_read", subject="half")
        written = bag() / "notes" / f"{cabinet_store.mirror_stem('half')}.md"
        on_disk = written.read_text(encoding="utf-8")

    assert read["text"] == "half �"
    assert on_disk == "half �"


@pytest.mark.asyncio
async def test_a_note_is_created_then_replaced_by_an_update() -> None:
    """One verb creates, one replaces, and the key is refused between them.

    A note is a document: `note_write` creates it and refuses a subject that
    already has one, so a second write can never overwrite what it did not
    read.  `note_update` is the replacement, and the markdown is rewritten
    whole — the file is not appended to.
    """
    async with Client(cabinet()) as client:
        wrote = await payload(
            client, "note_write", subject="Python", content="first", tags="py"
        )
        with pytest.raises(
            ToolError,
            match="already a note.*note_read.*note_update",
        ):
            await ask(client, "note_write", subject="Python", content="second")
        replaced = await payload(
            client, "note_update", subject="Python", content="second", tags=""
        )
        read = await payload(client, "note_read", subject="Python")
        with pytest.raises(ToolError, match="no note about"):
            await ask(client, "note_update", subject="missing", content="x")

    assert [wrote[key] for key in ("kind", "key", "title", "tags", "summary")] == [
        NOTE,
        "Python",
        "Python",
        "py",
        "",
    ]
    assert wrote["time"], "the write answers the row it stored, stamp and all"
    assert "mirror" not in wrote, "the file's path is the cabinet's, not the model's"
    assert replaced["tags"] == "", "a replacement is the document, not a patch"
    assert replaced["path"] == wrote["path"], "an update names the same file"
    # The path is the stem's to decide (`mirror_stem`), and that rule has a test
    # of its own: what this one is about is that the file was rewritten, not
    # what it is called.
    written = bag() / "notes" / f"{cabinet_store.mirror_stem('Python')}.md"
    assert written.read_text(encoding="utf-8") == "second"
    assert read["text"] == "second"
    assert read["path"] == wrote["path"] == written.relative_to(data_dir()).as_posix()
    assert (data_dir() / read["path"]).is_file(), "an agent's own tools can open it"
    assert "first" not in json.dumps(read), "the older body is gone"


@pytest.mark.asyncio
async def test_a_note_whose_file_is_gone_is_refused_by_name() -> None:
    """A document whose text is gone is not one with an empty text.

    The row is the address and the file is the document, so a person deleting
    or renaming the file leaves a row that cannot answer.  The reader names the
    document and says what happened instead of letting a raw
    `FileNotFoundError` out of the tool.
    """
    async with Client(cabinet()) as client:
        wrote = await payload(client, "note_write", subject="gone", content="body")
        (data_dir() / wrote["path"]).unlink()

        with pytest.raises(ToolError, match="file is gone"):
            await ask(client, "note_read", subject="gone")


@pytest.mark.asyncio
async def test_a_missing_mirror_does_not_take_the_whole_cabinet_down() -> None:
    """**One damaged document is one document, not a dead cabinet.**

    A changed embedding model makes the next open walk every vectorized
    document; a missing mirror raised there, so `sync` failed and *every* tool
    for that agent failed with it — including the ones that answer from rows
    alone.  The index reads the damaged document as having no text and names
    it; the row is still listed, and the reader above still refuses its file.
    """

    class AnotherEmbedder(StubEmbedder):
        def __init__(self) -> None:
            super().__init__(identity="stub:two")

    async with Client(cabinet()) as client:
        wrote = await payload(client, "note_write", subject="gone", content="body")
    (data_dir() / wrote["path"]).unlink()

    # A fresh server means a fresh `synced` set, and the changed identity makes
    # `sync` walk the corpus.
    async with Client(build_server(load(), embedder=AnotherEmbedder())) as client:
        listed = await payload(client, "note_list")
        with pytest.raises(ToolError, match="file is gone"):
            await ask(client, "note_read", subject="gone")

    assert [entry["key"] for entry in listed["entries"]] == ["gone"], (
        "the row is still listed; only its text is gone"
    )


@pytest.mark.asyncio
async def test_a_replace_indexes_the_row_the_update_hit(tmp_path: Path) -> None:
    """**A replacement's id is read from the row it updated, not from its snapshot.**

    `write(REPLACE)` reads the row id, then awaits the embedding.  A concurrent
    remove-and-create of the same key in that window replaces the row with a new
    rowid, and the old id used to carry the new keyword text and chunks — which
    no live row has, so the updated document vanished from both search legs until
    a rebuild.  The id is read back inside the write's own transaction.
    """

    class Swapping(StubEmbedder):
        """Embeds normally, but replaces the row once, between read and write."""

        def __init__(self, swap) -> None:
            super().__init__()
            self._swap = swap
            self._swapped = False

        async def embed(self, texts: list[str]) -> list[list[float]]:
            if not self._swapped:
                self._swapped = True
                await self._swap()
            return await super().embed(texts)

    async def swap() -> None:
        await store.remove(NOTE, "Python")
        await store.write(
            NOTE, "Python", text=f"{OTHER} interloper", embedder=StubEmbedder()
        )

    store = CabinetStore(tmp_path / "index.db")
    await store.sync(StubEmbedder())
    # **A live row above it keeps the old id from being reused.**  SQLite hands a
    # freed *max* rowid to the next insert, so the replaced row has to be the
    # earlier one — otherwise the concurrent create lands on the very id the
    # snapshot held and hides the defect.
    await store.write(NOTE, "Python", text=f"{WORD} first", embedder=StubEmbedder())
    await store.write(NOTE, "Other", text="unrelated", embedder=StubEmbedder())
    await store.write(
        NOTE,
        "Python",
        mode=REPLACE,
        text=f"{WORD} second",
        embedder=Swapping(swap),
    )

    by_words = await store.search(keywords=["second"], embedder=StubEmbedder())
    by_meaning = await store.search(sentences=[WORD], embedder=StubEmbedder())

    # Each leg ranks the updated row first; under the dead id both lost it —
    # the keyword text and the chunks belonged to no live row, so the decoy's
    # live row outranked the document the caller had just replaced.
    assert by_words["results"][0]["key"] == "Python", "the keyword leg lost it"
    assert by_meaning["results"][0]["key"] == "Python", "the meaning leg lost it"


def test_a_recorded_vector_index_that_lost_its_table_is_refused(tmp_path: Path) -> None:
    """The cabinet's half of the catalogue's rule.

    A corpus nobody has indexed has no table and no recorded identity, and the
    keyword leg still answers.  A recorded identity whose table is gone is
    damage, and the search refuses rather than answering keyword-only.
    """

    async def go() -> None:
        store = CabinetStore(tmp_path / "index.db")
        await store.sync(StubEmbedder())
        await store.write(NOTE, "one", text="some text", embedder=StubEmbedder())
        with connection_to(store.path) as connection:
            connection.execute("DROP TABLE cabinet_vec")

        with pytest.raises(RuntimeError, match="records a vector index"):
            await store.search(sentences=["some"], embedder=StubEmbedder())

        with connection_to(store.path) as connection:
            connection.execute("DELETE FROM index_meta WHERE key = 'vector_identity'")
        # A *keywords-only* search still answers, and says the meaning leg was
        # never built; a sentence would be a question nothing can answer.
        answer = await store.search(keywords=["some"], embedder=StubEmbedder())
        assert [row["key"] for row in answer["results"]] == ["one"]
        assert answer["meaning"] == "not_indexed"
        with pytest.raises(RuntimeError, match="semantic index is not built"):
            await store.search(sentences=["some"], embedder=StubEmbedder())

    asyncio.run(go())


def test_a_listing_orders_moments_and_windows_by_instant(tmp_path: Path) -> None:
    """Two notes in one repeated DST hour do not sort as offset strings.

    `2026-10-25T01:45:00+01:00` is 00:45Z and `2026-10-25T01:15:00+00:00` is
    01:15Z: the second is newer, but `01:45` sorts after `01:15` as text.  The
    same comparison decides whether a bound includes a row.
    """
    store = CabinetStore(tmp_path / "index.db")

    def add(key: str, stamp: str) -> None:
        with store._connect() as connection:
            connection.execute(
                "INSERT INTO cabinet_doc (kind, key, title, created_at,"
                " updated_at) VALUES (?, ?, ?, ?, ?)",
                (NOTE, key, key, stamp, stamp),
            )

    add("older", "2026-10-25T01:45:00+01:00")
    add("newer", "2026-10-25T01:15:00+00:00")

    listed = store.listing(NOTE)
    assert [entry["key"] for entry in listed["entries"]] == ["newer", "older"]

    # 02:00+01:00 is 01:00Z: after `older` (00:45Z), before `newer` (01:15Z).
    windowed = store.listing(NOTE, since="2026-10-25T02:00:00+01:00")
    assert [entry["key"] for entry in windowed["entries"]] == ["newer"]


def test_a_connection_is_closed_on_the_way_out(tmp_path: Path) -> None:
    """`with sqlite3.connect(...)` commits; it does not close.

    A connection per call that is never closed is a handle leak, and on Windows
    it is a file another process cannot delete — the rule the turn store and
    the catalogue already state.
    """
    store = CabinetStore(tmp_path / "index.db")

    with store._connect() as connection:
        assert connection.execute("SELECT 1").fetchone()[0] == 1

    with pytest.raises(sqlite3.ProgrammingError):
        connection.execute("SELECT 1")


def test_a_date_only_until_excludes_the_next_midnight_on_a_moment_axis(
    tmp_path: Path,
) -> None:
    """A date names a whole day; the following day's first instant is outside it.

    `normalize_bound` advances a date-only `until` to the next local midnight,
    and the moment axis compared it inclusively — so a row written exactly at
    midnight of the day after the named one came back under a bound that
    excluded it.  The moments are built in the runner's zone, so the assertion
    is about the rule rather than about UTC+8.
    """
    store = CabinetStore(tmp_path / "index.db")

    def add(key: str, stamp: str) -> None:
        with store._connect() as connection:
            connection.execute(
                "INSERT INTO cabinet_doc (kind, key, title, created_at,"
                " updated_at) VALUES (?, ?, ?, ?, ?)",
                (NOTE, key, key, stamp, stamp),
            )

    add("named day", at(datetime(2026, 1, 1, 23, 59, 59)))
    add("next midnight", at(datetime(2026, 1, 2, 0, 0, 0)))

    listed = store.listing(NOTE, until="2026-01-01")

    assert [entry["key"] for entry in listed["entries"]] == ["named day"]


def test_a_listing_counts_and_pages_one_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write between the two statements used to split the page from `total`.

    The count and the page were separate autocommit reads.  A row committed
    between them appeared on the page but not in `total`, so a caller paging by
    `offset + len(entries) < total` either repeated or skipped a row.
    """
    store = CabinetStore(tmp_path / "index.db")
    with store._connect() as connection:
        connection.execute(
            "INSERT INTO cabinet_doc (kind, key, title, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (
                NOTE,
                "one",
                "one",
                "2026-10-25T01:00:00+00:00",
                "2026-10-25T01:00:00+00:00",
            ),
        )
    real_connect = store._connect

    class Interleaving:
        def __init__(self) -> None:
            self.manager = real_connect()
            self.injected = False

        def execute(self, sql: str, params=()):
            found = self.connection.execute(sql, params)
            if sql.startswith("SELECT COUNT") and not self.injected:
                self.injected = True
                other = connect_to(store.path)
                other.execute(
                    "INSERT INTO cabinet_doc (kind, key, title, created_at,"
                    " updated_at) VALUES (?, ?, ?, ?, ?)",
                    (
                        NOTE,
                        "two",
                        "two",
                        "2026-10-25T02:00:00+00:00",
                        "2026-10-25T02:00:00+00:00",
                    ),
                )
                other.commit()
                other.close()
            return found

        def __enter__(self):
            self.connection = self.manager.__enter__()
            return self

        def __exit__(self, *exc):
            return self.manager.__exit__(*exc)

    monkeypatch.setattr(store, "_connect", Interleaving)
    listed = store.listing(NOTE)

    assert listed["total"] == 1
    assert [entry["key"] for entry in listed["entries"]] == ["one"]


def test_a_mirror_reaches_the_disk_before_its_name_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**A crash between the rename and writeback must not publish an empty file.**

    The mirror is the document's only copy, and `write_text` + `os.replace`
    renames a temporary whose bytes may not have reached the disk.  The shared
    `stage`/`replace_file` pair flushes and fsyncs first; the order is the
    claim, so the test records both calls.
    """
    from slife2.libs.host import paths as host_paths

    events: list[str] = []
    real_replace = cabinet_store.replace_file

    def replace(src: Path, dst: Path) -> None:
        events.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(cabinet_store, "replace_file", replace)
    monkeypatch.setattr(host_paths.os, "fsync", lambda fd: events.append("fsync"))

    cabinet_store._write_mirror(tmp_path, "notes/x.md", "body")

    assert events == ["fsync", "replace"]
    assert (tmp_path / "notes" / "x.md").read_text(encoding="utf-8") == "body"


def test_two_mirror_writes_do_not_share_a_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Overlapping writes of one key once raced on `<name>.tmp`.

    Both wrote the same temporary path and both moved it; the second `replace`
    found nothing and raised *after* the row was committed, so a save that had
    stored its note reported a failure.  The pause makes both writers reach the
    move together, which is the window that used to fail.
    """
    from slife2.libs.host import paths as host_paths

    real_replace = host_paths.os.replace

    def replace(src: Path, dst: Path) -> None:
        time.sleep(0.01)
        real_replace(src, dst)

    # The mirror publishes through the shared `stage`/`replace_file` pair, so
    # the rename being slowed is that module's `os.replace`.
    monkeypatch.setattr(host_paths.os, "replace", replace)
    errors: list[BaseException] = []

    def write(text: str) -> None:
        try:
            cabinet_store._write_mirror(tmp_path, "notes/x.md", text)
        except BaseException as exc:  # noqa: BLE001 - the assertion is the failure
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(f"body {i}",)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)  # timeouts: the test's own rendezvous

    assert not errors, errors
    assert (tmp_path / "notes" / "x.md").read_text(encoding="utf-8") in (
        "body 0",
        "body 1",
    )


@pytest.mark.asyncio
async def test_one_day_is_one_document_and_an_update_replaces_it() -> None:
    """A day is a key, so a second entry for it is a replacement, not a fact.

    `diary_write` creates the day and refuses one that already exists, naming
    `read` and `update` as the way on; `diary_update` replaces the whole entry,
    markdown included; and `diary_remove` deletes the day — the same four verbs
    a note has.
    """
    async with Client(cabinet()) as client:
        await ask(client, "diary_write", content="morning", date="2026-10-11")
        with pytest.raises(
            ToolError,
            match="already a diary entry.*diary_read.*diary_update",
        ):
            await ask(client, "diary_write", content="evening", date="2026-10-11")
        await ask(
            client,
            "diary_update",
            content="morning and evening",
            date="2026-10-11",
        )
        read = await payload(client, "diary_read", date="2026-10-11")
        mirror = (bag() / "diary" / "2026-10-11.md").read_text(encoding="utf-8")
        removed = await payload(client, "diary_remove", date="2026-10-11")
        with pytest.raises(ToolError, match="no diary entry"):
            await ask(client, "diary_read", date="2026-10-11")

    assert read["text"] == "morning and evening", "the update is the whole entry"
    assert read["key"] == read["time"] == "2026-10-11", "a day is its own axis"
    assert mirror == "morning and evening"
    assert removed == {"kind": DIARY, "key": "2026-10-11", "removed": True}
    assert not (bag() / "diary" / "2026-10-11.md").exists()


@pytest.mark.asyncio
async def test_a_report_is_one_document_under_one_title() -> None:
    """A title is a key; an update replaces the report and keeps its arrival.

    The period is part of the document, so a replacement carries the one it
    wants — and an omitted one is cleared, because a replacement is not a
    patch.  The listing's time is still when the report first arrived.
    """
    async with Client(cabinet()) as client:
        wrote = await payload(
            client,
            "report_write",
            title="weekly",
            content="week one",
            period_start="2026-10-05",
            period_end="2026-10-11",
        )
        with pytest.raises(
            ToolError,
            match="already a report.*report_read.*report_update",
        ):
            await ask(client, "report_write", title="weekly", content="week two")
        replaced = await payload(
            client,
            "report_update",
            title="weekly",
            content="week one and two",
            period_start="2026-10-05",
            period_end="2026-10-18",
        )
        read = await payload(client, "report_read", title="weekly")
        assert (data_dir() / wrote["path"]).is_file(), "the write names its file"
        listed = await payload(client, "report_list")
        cleared = await payload(
            client, "report_update", title="weekly", content="week one and two"
        )
        removed = await payload(client, "report_remove", title="weekly")
        with pytest.raises(ToolError, match="no report called"):
            await ask(client, "report_read", title="weekly")

    assert wrote["time"] == replaced["time"], "a replacement does not move a report"
    assert replaced["path"] == wrote["path"], "an update names the same file"
    assert read["text"] == "week one and two"
    assert keys(listed["entries"]) == ["weekly"]
    assert read["period_start"] == "2026-10-05"
    assert read["period_end"] == "2026-10-18"
    assert cleared["period_start"] == "" and cleared["period_end"] == "", (
        "an omitted period is cleared, not kept"
    )
    assert removed == {"kind": REPORT, "key": "weekly", "removed": True}


@pytest.mark.asyncio
async def test_a_bad_date_is_refused_rather_than_stored() -> None:
    """`2026-13-45` is a typo, and a diary keyed by it is a day that cannot sort."""
    async with Client(cabinet()) as client:
        with pytest.raises(ToolError, match="is not a date"):
            await ask(client, "diary_write", content="x", date="2026-13-45")

    assert store().get(DIARY, "2026-13-45") is None


@pytest.mark.asyncio
async def test_removing_a_note_takes_its_file_row_and_vectors() -> None:
    """A remove is one operation over three stores, or it is a leak."""
    async with Client(cabinet()) as client:
        await ask(client, "note_write", subject="gone", content=f"{WORD} here")
        assert (bag() / "notes" / "gone.md").exists()
        answer = await payload(client, "note_remove", subject="gone")
        with pytest.raises(ToolError, match="no note about"):
            await ask(client, "note_read", subject="gone")

    assert answer == {"kind": NOTE, "key": "gone", "removed": True}
    assert not (bag() / "notes" / "gone.md").exists()
    assert store().get(NOTE, "gone") is None
    with store()._connect() as connection:
        orphans = connection.execute(
            "SELECT COUNT(*) AS n FROM cabinet_vec"
            " WHERE rowid NOT IN (SELECT id FROM cabinet_chunk)"
        ).fetchone()["n"]
    assert int(orphans) == 0, "a deleted row's vectors go with it"


@pytest.mark.asyncio
async def test_a_listing_is_a_page_a_caller_can_walk() -> None:
    """**The envelope is `turn_list`'s, so `offset` is the one arithmetic a model
    needs**: `total` is counted before the page is cut, which is what makes
    "there are three and here are two" answerable rather than guessed from a
    full page.  Each entry is a row to *choose* from and not the document
    itself, which is what keeps a page of fifty inside the budget the harness
    spends on a tool result.
    """
    async with Client(cabinet()) as client:
        for index in range(3):
            await ask(
                client, "note_write", subject=f"n{index}", content=f"body {index}"
            )
        first = await payload(client, "note_list", limit=2)
        second = await payload(client, "note_list", limit=2, offset=2)

    assert (first["total"], first["limit"], first["offset"]) == (3, 2, 0)
    assert len(first["entries"]) == 2
    assert first["offset"] + len(first["entries"]) < first["total"], "there is more"
    assert (second["offset"], second["total"]) == (2, 3)
    assert second["offset"] + len(second["entries"]) == second["total"], "the end"
    assert keys(second["entries"]) == ["n0"], "and it is where the first page stopped"
    assert set(first["entries"][0]) == {
        "kind",
        "key",
        "title",
        "time",
        "tags",
        "summary",
        "path",
        "excerpt",
    }, "the row itself, and not its body"
    assert first["entries"][0]["excerpt"] == "body 2"
    assert (data_dir() / first["entries"][0]["path"]).is_file(), (
        "the path is the agent's: its own tools open the same file"
    )


@pytest.mark.asyncio
async def test_an_offset_past_sqlite_is_the_empty_page() -> None:
    """A page start beyond SQLite's integer range is still "past the end".

    The listing floored an offset at zero and did not cap the other end, so a
    model that wrote more digits than SQLite binds made `note_list` answer
    `OverflowError` out of the query — an internal error where the page, the
    total and the offset applied are the whole answer.
    """
    async with Client(cabinet()) as client:
        await ask(client, "note_write", subject="n0", content="body 0")
        page = await payload(client, "note_list", offset=2**63)

    assert page["entries"] == []
    assert page["total"] == 1
    assert page["offset"] == 2**63 - 1


# --- files: bytes on disk, never in the index ---------------------------------


@pytest.mark.asyncio
async def test_a_saved_file_is_copied_never_moved() -> None:
    """What the model points at stays where it is; the cabinet keeps its own."""
    source = data_dir() / "report.txt"
    source.write_bytes(b"the contents\n")

    async with Client(cabinet()) as client:
        saved = await payload(
            client, "file_save", paths=[str(source)], summary=f"a {WORD} file"
        )
        read = await payload(
            client, "file_read", path="documents/report.txt", mode="char"
        )
        kept = data_dir() / saved["saved"][0]["path"]
        assert kept.is_file(), "an agent's own tools can open the saved copy"
        removed = await payload(client, "file_remove", path="documents/report.txt")
        listed = await payload(client, "file_list")

    assert keys(saved["saved"]) == ["documents/report.txt"]
    assert saved["saved"][0]["size"] == len(b"the contents\n")
    assert saved["saved"][0]["path"] == "agents/jack/cabinet/documents/report.txt"
    assert read["text"] == "the contents\n"
    assert read["path"] == saved["saved"][0]["path"], "the reader names the same file"
    assert read["chars"] == len("the contents\n")
    assert source.read_bytes() == b"the contents\n", "the original stays"
    assert removed == {"kind": FILE, "key": "documents/report.txt", "removed": True}
    assert listed["total"] == 0 and listed["entries"] == []


@pytest.mark.asyncio
async def test_a_cancelled_save_leaves_no_claimed_file(
    isolated_runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**Cancellation is an ending too, and it used to keep the empty file.**

    `unique_path` claims the destination before the bytes arrive, and the
    take-back was `except Exception` — which does not catch `CancelledError`.
    A call cancelled during the copy left an empty file no listing showed and
    no remove could reach, permanently occupying the name.
    """
    source = data_dir() / "cancelled.txt"
    source.write_bytes(b"the bytes\n")
    opened = store_of(index_path("jack"))
    real = cabinet_server.off_loop

    async def cancel_copy(func, *args, **kwargs):
        if func is cabinet_server._write_with_abort:
            raise asyncio.CancelledError
        return await real(func, *args, **kwargs)

    monkeypatch.setattr(cabinet_server, "off_loop", cancel_copy)
    with pytest.raises(asyncio.CancelledError):
        await cabinet_server._save_entry(
            opened, str(source), title="", tags="", summary="", category=""
        )

    assert not (opened.root / "documents" / "cancelled.txt").exists()


@pytest.mark.asyncio
async def test_a_relative_local_path_is_the_models_working_directory() -> None:
    """**A relative path is the data directory's, not this daemon's.**

    The agent's tools run in the data directory, so a path one of them printed
    is relative to it.  The cabinet's own process runs in `runtime/`, so
    resolving a relative path here named a different file — or, as here, no
    file at all.
    """
    source = data_dir() / "relative.txt"
    source.write_bytes(b"found\n")

    async with Client(cabinet()) as client:
        saved = await payload(client, "file_save", paths=["relative.txt"])
        read = await payload(
            client, "file_read", path="documents/relative.txt", mode="char"
        )

    assert saved["saved"][0]["source"] == str(source), "the resolved source is kept"
    assert read["text"] == "found\n"


@pytest.mark.asyncio
async def test_two_files_of_one_name_are_two_files() -> None:
    """A cabinet that keeps one of them is a cabinet that lost the other."""
    first = data_dir() / "one" / "notes.txt"
    second = data_dir() / "two" / "notes.txt"
    for path in (first, second):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.parent.name, encoding="utf-8")

    async with Client(cabinet()) as client:
        await ask(client, "file_save", paths=[str(first)])
        await ask(client, "file_save", paths=[str(second)])
        listed = await payload(client, "file_list")

    assert set(keys(listed["entries"])) == {
        "documents/notes.txt",
        "documents/notes-2.txt",
    }
    assert listed["total"] == 2
    assert (bag() / "documents" / "notes.txt").read_text(encoding="utf-8") == "one"
    assert (bag() / "documents" / "notes-2.txt").read_text(encoding="utf-8") == "two"


@pytest.mark.asyncio
async def test_a_url_is_fetched_and_its_text_read_back(monkeypatch) -> None:
    """A URL is the second source `file_save` takes, and the bytes are stored.

    The site's filename and media type are what the row records, the URL is the
    row's `source`, and `file_read` reads the fetched text like any other saved
    file — which is the point of fetching it into the cabinet rather than
    leaving it at the URL.
    """

    async def fetch(url: str) -> tuple[bytes, str]:
        assert url == "https://example.test/reports/weekly.txt"
        return b"the fetched text\n", "text/plain"

    monkeypatch.setattr(cabinet_server, "_fetch_url", fetch)

    async with Client(cabinet()) as client:
        saved = await payload(
            client, "file_save", paths=["https://example.test/reports/weekly.txt"]
        )
        read = await payload(
            client, "file_read", path="documents/weekly.txt", mode="char"
        )

    row = saved["saved"][0]
    assert row["key"] == "documents/weekly.txt"
    assert row["source"] == "https://example.test/reports/weekly.txt"
    assert row["mime"] == "text/plain"
    assert row["size"] == len(b"the fetched text\n")
    assert read["text"] == "the fetched text\n"


def test_a_fetched_name_is_the_sites_name_and_never_a_path() -> None:
    """The name is the URL's last segment, made into one filename."""
    assert cabinet_server._download_name("https://e.test/a/report.pdf", "") == (
        "report.pdf"
    )
    assert cabinet_server._download_name("https://e.test/a/report", "text/plain") == (
        "report.txt"
    )
    assert cabinet_server._download_name("https://e.test/", "text/plain") == (
        "download.txt"
    )
    assert cabinet_server._download_name("https://e.test/a/../../etc/passwd", "") == (
        "passwd"
    )
    assert cabinet_server._download_name("https://e.test/a/a%2Fb.txt", "") == "a-b.txt"
    assert cabinet_server._download_name("https://e.test/a/CON", "") == "_CON"
    # **A device name is reserved with any extension**, not only the last one:
    # Windows reads `NUL.tar.gz` as the device too, and `Path.stem` stripped
    # only `.gz`, so the save target was the device namespace.
    assert (
        cabinet_server._download_name("https://e.test/NUL.tar.gz", "") == "_NUL.tar.gz"
    )
    assert cabinet_server._download_name("https://e.test/CON.a.b", "") == "_CON.a.b"


def test_a_url_that_points_at_this_machine_is_refused() -> None:
    """**A fetched URL reaches the internet, not this machine.**

    A literal address is the address itself, so it is checked before a request
    is made; `localhost` is the same destination written as a name.  The
    schemes that are not `http(s)` and a URL carrying credentials are refused
    for their own reasons.
    """
    for url in (
        "http://127.0.0.1/x",
        "http://[::1]/x",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/x",
        "http://localhost/x",
        "http://localhost./x",
        "http://2130706433/x",
        "http://0x7f000001/x",
        "http://user:pass@example.test/x",
        "file:///etc/passwd",
        "ftp://example.test/x",
    ):
        with pytest.raises(ToolError):
            cabinet_server._checked_url(url)

    assert cabinet_server._checked_url("https://example.test/a.txt").hostname == (
        "example.test"
    )


@pytest.mark.asyncio
async def test_a_public_redirect_is_followed_and_its_body_returned() -> None:
    """A relative redirect stays on the same public site, and the fetch follows
    it; the media type is the one the site answered with."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/start":
            return httpx2.Response(302, headers={"location": "/final"})
        return httpx2.Response(
            200,
            headers={"content-type": "text/plain; charset=utf-8"},
            content=b"hello",
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        found = await cabinet_server._fetch_url(
            "https://example.test/start", client=client
        )

    assert found == (b"hello", "text/plain")


@pytest.mark.asyncio
async def test_a_redirect_to_a_private_address_is_refused() -> None:
    """A public URL answering `302 http://127.0.0.1/` is the same request."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(302, headers={"location": "http://127.0.0.1/secret"})

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        with pytest.raises(ToolError, match="this machine|private network"):
            await cabinet_server._fetch_url("https://example.test/start", client=client)


@pytest.mark.asyncio
async def test_a_fetch_is_stopped_at_the_size_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A server that streams for ever is stopped, not followed."""
    monkeypatch.setattr(cabinet_server, "MAX_FETCH_BYTES", 10)

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=b"x" * 11)

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as client:
        with pytest.raises(ToolError, match="larger than"):
            await cabinet_server._fetch_url("https://example.test/big", client=client)


@pytest.mark.asyncio
async def test_a_source_that_is_neither_a_path_nor_an_http_url_is_refused() -> None:
    """A refused source is the answer's `failed` part, not a raised call.

    `file_save` names several sources, and which of them were stored is what
    the caller's next move depends on, so a refusal is answered rather than
    raised — one source's failure cannot take the call's other half with it.
    """
    async with Client(cabinet()) as client:
        ftp = await payload(client, "file_save", paths=["ftp://example.test/x"])
        missing = await payload(client, "file_save", paths=["/no/such/file"])

    assert ftp["saved"] == []
    assert ftp["failed"][0]["source"] == "ftp://example.test/x"
    assert "not an http" in ftp["failed"][0]["error"]
    assert missing["saved"] == []
    assert missing["failed"][0]["source"] == "/no/such/file"
    assert "no such file" in missing["failed"][0]["error"]


@pytest.mark.asyncio
async def test_a_failed_source_does_not_take_the_saved_ones_with_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The answer says what was stored, so a retry starts from the truth.**

    A later URL that cannot be fetched used to raise after the earlier files
    were copied: the call said it failed while documents it did not mention
    were in the cabinet, and a retry stored them again under `-1` names.
    """
    source = data_dir() / "first.txt"
    source.write_bytes(b"the first\n")
    url = "https://example.test/gone.txt"

    async def fetch(entry: str) -> tuple[bytes, str]:
        raise ToolError(f"could not fetch {entry}: the site is gone")

    monkeypatch.setattr(cabinet_server, "_fetch_url", fetch)

    async with Client(cabinet()) as client:
        answer = await payload(client, "file_save", paths=[str(source), url])
        listed = await payload(client, "file_list")

    assert keys(answer["saved"]) == ["documents/first.txt"]
    assert answer["failed"] == [
        {"source": url, "error": f"could not fetch {url}: the site is gone"}
    ]
    assert keys(listed["entries"]) == ["documents/first.txt"], "the stored file is real"


@pytest.mark.asyncio
async def test_a_saved_file_needs_no_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    """**A file is keyword text and has no vector**, so its save asks no model.

    The store's write takes an embedder for the vectorized kinds only; a saved
    file — like a dump and an image — passes none.  The cabinet is opened first,
    so its one sync is already done, and asking for an embedder after that is
    the failure this test would see: a save of bytes must not open an embedding
    connection, let alone fail when the endpoint is down.
    """
    source = data_dir() / "no-model.txt"
    source.write_bytes(b"stored without a model\n")

    async def unreachable(connection: object) -> Any:
        raise AssertionError("file_save asked for an embedder")

    async with Client(cabinet()) as client:
        await payload(client, "file_list")  # opens and syncs this cabinet
        monkeypatch.setattr(
            "slife2.clients.embedder.EmbedderConnection.get", unreachable
        )
        answer = await payload(client, "file_save", paths=[str(source)])

    assert keys(answer["saved"]) == ["documents/no-model.txt"]
    assert answer["failed"] == []


# --- images: bytes, addressed by content ------------------------------------


@pytest.mark.asyncio
async def test_an_image_is_stored_once_and_read_back_as_a_data_url() -> None:
    """Two attaches of one picture are one row; `image_source` answers a URL."""
    async with Client(cabinet()) as client:
        first = await payload(client, "image_save", url="data:image/png;base64,AAAA")
        again = await payload(client, "image_save", url="data:image/png;base64,AAAA")
        read = await payload(client, "image_source", key=first["key"])
        with pytest.raises(ToolError, match="'note', 'diary', 'file' or 'report'"):
            await ask(client, "cabinet_search", kind=IMAGE)
        browsed = await payload(client, "cabinet_search")

    assert first["key"] == again["key"], "content-addressed, so one file and row"
    assert first["key"].startswith("pictures/")
    assert first["mime"] == "image/png"
    assert first["size"] == 3
    assert read["url"].startswith("data:image/png;base64,")
    assert first["key"] not in keys(browsed["results"]), (
        "an image is addressed by its turn, not ranked"
    )


@pytest.mark.asyncio
async def test_an_image_url_is_kept_without_being_fetched() -> None:
    """The URL is the source; nothing here makes a request nobody asked for."""
    url = "https://example.test/shot.png"
    async with Client(cabinet()) as client:
        saved = await payload(client, "image_save", url=url)
        read = await payload(client, "image_source", key=saved["key"])

    assert saved["source"] == url
    assert saved["size"] == 0, "no bytes here: the provider fetches it"
    assert read["url"] == url


@pytest.mark.asyncio
async def test_removing_an_image_takes_its_bytes_with_it() -> None:
    """The kind is bytes-backed, so a removal is a row *and* a file."""
    async with Client(cabinet()) as client:
        saved = await payload(client, "image_save", url="data:image/png;base64,AAAA")

    path = index_path("jack").parent / saved["key"]
    assert path.is_file()

    store = store_of(index_path("jack"))
    assert await store.remove(IMAGE, saved["key"]) is not None
    assert not path.is_file()


@pytest.mark.asyncio
async def test_a_failed_image_save_keeps_bytes_a_row_references(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**A take-back must not orphan a concurrent save's row.**

    The bytes are content-addressed, so two saves of one picture share one file.
    A save whose row-write fails takes the file back only while no row needs it:
    a concurrent save that committed its row in the window still points at the
    bytes, and discarding them would leave that row (and every marker naming it)
    over a file that is gone.
    """
    real_write = CabinetStore.write

    async def commit_then_fail(self, kind, key, **kwargs):
        if kind == IMAGE:
            # A concurrent save commits the row for this same content address…
            await real_write(self, kind, key, **kwargs)
            # …and then this call's own row-write fails.
            raise RuntimeError("the row write failed")
        return await real_write(self, kind, key, **kwargs)

    monkeypatch.setattr(CabinetStore, "write", commit_then_fail)
    async with Client(cabinet()) as client:
        with pytest.raises(ToolError):
            await ask(client, "image_save", url="data:image/png;base64,AAAA")

    opened = store_of(index_path("jack"))
    with opened._connect() as connection:
        rows = connection.execute(
            "SELECT file_path FROM cabinet_doc WHERE kind = ?", (IMAGE,)
        ).fetchall()
    assert len(rows) == 1, "the concurrent save's row is there"
    assert (opened.root / str(rows[0]["file_path"])).is_file(), (
        "a row references the bytes, so they were not taken back"
    )


@pytest.mark.asyncio
async def test_a_file_with_no_text_is_read_as_an_escaped_rendering() -> None:
    """**A binary file is not refused; it is shown, bounded, for what it is.**

    A PDF's header stays readable and its bytes become `\\xNN` escapes, so the
    model sees `%PDF` and stops.  Refusing here would deny it the same look the
    dump readers give an arbitrary tool result.
    """
    binary = data_dir() / "scan.pdf"
    binary.write_bytes(b"%PDF-1.7\n\x00\x01\x02\xff\xfe binary\n")

    async with Client(cabinet()) as client:
        await ask(client, "file_save", paths=[str(binary)])
        read = await payload(
            client, "file_read", path="documents/scan.pdf", mode="char"
        )

    assert "%PDF-1.7" in read["text"]
    assert r"\x00\x01\x02" in read["text"], "the bytes are escapes, not NULs"
    assert read["chars"] == len(read["text"])


@pytest.mark.asyncio
async def test_a_file_past_two_megabytes_is_read_in_a_window() -> None:
    """**No read cap**: both readers stream, so a large file is a window too.

    `file_read` counts the file once without holding it, then seeks the window —
    a line page or a character slice.  The answer is the same shape as a small
    file's; only the time to reach the window grows with its offset.
    """
    source = data_dir() / "huge.txt"
    source.write_bytes(("x" * 79 + "\n").encode() * 40_000 + b"the last line\n")
    size = source.stat().st_size

    async with Client(cabinet()) as client:
        saved = await payload(client, "file_save", paths=[str(source)])
        key = saved["saved"][0]["key"]
        by_line = await payload(client, "file_read", path=key)
        by_char = await payload(client, "file_read", path=key, mode="char", limit=100)

    assert by_line["lines"] == 40_001
    assert by_line["next"] > 1
    assert by_char["text"] == "x" * 79 + "\n" + "x" * 20, "characters, newline and all"
    assert by_char["chars"] == size, "the total is counted without holding the file"
    assert by_char["next"] == 100


@pytest.mark.asyncio
async def test_a_sentence_inside_a_binary_file_is_still_findable() -> None:
    """**The reason a binary is not refused**: it may carry a sentence."""
    source = data_dir() / "blob.bin"
    source.write_bytes(b"\x00\x01\x02 the secret sentence \xff\xfe\n")

    async with Client(cabinet()) as client:
        saved = await payload(client, "file_save", paths=[str(source)])
        found = await payload(
            client,
            "file_grep",
            path=saved["saved"][0]["key"],
            pattern="secret sentence",
        )

    assert found["matched"] == 1
    assert found["matches"][0]["line"] == 1
    assert "the secret sentence" in found["matches"][0]["text"]


@pytest.mark.asyncio
async def test_text_in_another_encoding_is_read() -> None:
    """A `.txt` from cmd is GBK, and refusing it would refuse text that exists.

    `decode`'s own unit test names the encoding; this one asserts the reader
    hands back the decoded text rather than a page of replacement characters.
    """
    gbk = data_dir() / "gbk.txt"
    gbk.write_bytes("中文记录\n".encode("gb18030"))
    utf8 = data_dir() / "utf8.txt"
    utf8.write_bytes(b"plain\n")

    async with Client(cabinet()) as client:
        await ask(client, "file_save", paths=[str(gbk), str(utf8)])
        decoded = await payload(
            client, "file_read", path="documents/gbk.txt", mode="char"
        )
        plain = await payload(
            client, "file_read", path="documents/utf8.txt", mode="char"
        )

    assert "中文记录" in decoded["text"]
    assert plain["text"] == "plain\n"


@pytest.mark.asyncio
async def test_a_binary_sniff_beats_a_wrong_guess() -> None:
    """UTF-16's BOM is settled first, so it is not read as a binary by its NULs."""
    utf16 = data_dir() / "utf16.txt"
    utf16.write_bytes("记录\n".encode("utf-16"))

    async with Client(cabinet()) as client:
        await ask(client, "file_save", paths=[str(utf16)])
        answer = await payload(client, "file_read", path="documents/utf16.txt")

    assert "记录" in answer["text"]


@pytest.mark.asyncio
async def test_a_saved_file_is_read_in_windows_like_a_dump() -> None:
    """**The same window over a file that `dump_read` gives a dump.**

    The file on disk stays whole; the answer is bounded by `messages.tool_result.bytes`
    and `next` names the line the following window starts at.
    """
    source = data_dir() / "long.txt"
    source.write_text(
        "\n".join(f"line {number} of a saved file" for number in range(1, 4001)),
        encoding="utf-8",
    )

    async with Client(cabinet()) as client:
        await ask(client, "file_save", paths=[str(source)])
        first = await payload(client, "file_read", path="documents/long.txt")
        assert first["next"] > 1, first
        second = await payload(
            client, "file_read", path="documents/long.txt", offset=first["next"]
        )

    assert first["lines"] == 4000
    assert first["text"].splitlines()[0].endswith("line 1 of a saved file")
    assert f"line {first['next']} of a saved file" in second["text"]
    assert "line 1 of a saved file" not in second["text"]


@pytest.mark.asyncio
async def test_a_saved_file_is_searched_like_a_dump() -> None:
    """**The same search over a file that `dump_grep` gives a dump.**"""
    source = data_dir() / "grep.txt"
    source.write_text(
        "\n".join(
            f"line {number} of a saved file" + (" MARKER" if number % 100 == 0 else "")
            for number in range(1, 301)
        ),
        encoding="utf-8",
    )

    async with Client(cabinet()) as client:
        await ask(client, "file_save", paths=[str(source)])
        found = await payload(
            client, "file_grep", path="documents/grep.txt", pattern="marker"
        )
        some = await payload(
            client, "file_grep", path="documents/grep.txt", pattern="line", limit=5
        )
        after = await payload(
            client,
            "file_grep",
            path="documents/grep.txt",
            pattern="line",
            char=some["next"],
            limit=5,
        )
        by_char = await payload(
            client,
            "file_read",
            path="documents/grep.txt",
            mode="char",
            offset=found["matches"][0]["char"],
            limit=6,
        )

    assert found["matched"] == 3
    assert found["matches"][0]["line"] == 100
    assert by_char["text"] == "MARKER", "the character address is the match"
    assert some["matched"] == 300
    assert [match["line"] for match in some["matches"]] == [1, 2, 3, 4, 5]
    assert some["next"] > some["matches"][-1]["char"], "the address moves on"
    assert [match["line"] for match in after["matches"]] == [6, 7, 8, 9, 10]


@pytest.mark.asyncio
async def test_a_vectorized_write_that_cannot_embed_stores_nothing() -> None:
    """The contract an agent-written document keeps: embed before writing.

    A note that cannot be embedded is a note the meaning leg can never find, so
    the write raises before the row or its file exists.
    """
    server = build_server(load(), embedder=FailingEmbedder())
    mirror = bag() / "notes" / f"{cabinet_store.mirror_stem('orphan')}.md"

    async with Client(server) as client:
        with pytest.raises(Exception, match="down"):
            await ask(client, "note_write", subject="orphan", content="no vector")

    assert store().get(NOTE, "orphan") is None
    assert not mirror.exists()


class ShortEmbedder(StubEmbedder):
    """An endpoint that answers with one vector fewer than it was asked for.

    **Every answer but a single-text one**, and that is what lets it be used
    twice: a one-chunk document embeds correctly, so a test can write a corpus
    with it and then watch a *later* call be refused — a two-chunk document at
    the write path, a two-sentence search at the other — instead of having the
    first write fail and never reaching the thing under test.
    """

    identity: str = "stub:short"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await super().embed(texts[:-1] if len(texts) > 1 else texts)


#: Two paragraphs past the chunk size, so this document is more than one chunk —
#: without that, a short answer *is* the whole answer and the row stays sound.
TWO_CHUNKS = "x" * 1200 + "\n\n" + "y" * 1200


@pytest.mark.asyncio
async def test_a_short_embedding_answer_is_refused_at_the_write_path() -> None:
    """**A partial answer is the hole `sync` cannot see, and this path took it.**

    `place` writes one chunk row per vector it is handed and marks the document
    tried either way, so a document embedded only in part is one `embed_missing`
    never selects again: the rest of it unreachable by meaning while the keyword
    leg still finds it, and `sync` reporting the cabinet ready.  Every other
    embedding path in the tree refuses a short answer (`index.checked_vectors`);
    the cabinet's save path was the one that did not, and it is the worst place
    to miss it — the mark is what makes the hole permanent.
    """
    server = build_server(load(), embedder=ShortEmbedder())

    async with Client(server) as client:
        with pytest.raises(Exception, match="searchable only by keyword"):
            await ask(client, "note_write", subject="partial", content=TWO_CHUNKS)

    assert store().get(NOTE, "partial") is None, "a write that raised stored nothing"
    assert not list((bag() / "notes").glob("partial*")), "and wrote no mirror"


@pytest.mark.asyncio
async def test_a_short_embedding_answer_is_refused_at_the_search_path() -> None:
    """A query vector that never arrived is a question with no answer.

    The search pairs each sentence with its own ranked list, so an unchecked
    short answer reached that pairing as a `zip` of two lists of different
    lengths — a `ValueError` naming the symptom three steps from the fact, in a
    tool a model calls.  The check is the one every other embedding path makes;
    the sentence is this corpus's.
    """
    async with Client(cabinet()) as client:
        await ask(client, "note_write", subject="alpha", content=f"a note about {WORD}")

    server = build_server(load(), embedder=ShortEmbedder())
    async with Client(server) as client:
        with pytest.raises(Exception, match="cannot say what a document is about"):
            await ask(client, "cabinet_search", sentences=[WORD, OTHER])


# --- finding ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_two_legs_answer_different_questions() -> None:
    """Words are certain and a sentence is graded — and words are measured too.

    `tool_search`'s rule, restated for a cabinet: the words go to the leg that
    asks for all of them and, when no sentence is given, to the meaning leg as
    a sentence made of them; a sentence goes to the meaning leg alone. The page
    is ordered words-first, so the column a reader sees is the column that
    ordered it.
    """
    async with Client(cabinet()) as client:
        await ask(client, "note_write", subject="alpha", content=f"{WORD} in the body")
        await ask(client, "note_write", subject="beta", content="nothing to match")
        # One row, because the worded row is first and the routed meaning leg
        # also returns the unrelated note behind it at similarity 0.
        by_words = await payload(client, "cabinet_search", keywords=[WORD], limit=1)
        by_meaning = await payload(
            client, "cabinet_search", sentences=[f"{WORD} in the body"]
        )

    assert set(by_words) == {
        "results",
        "best",
        "confidence",
        "browsed",
        "limit",
        "meaning",
    }
    assert by_words["meaning"] == "ok"
    assert by_words["best"] == 1.0
    assert by_words["confidence"] == "sure"
    assert by_words["browsed"] is False
    assert keys(by_words["results"]) == ["alpha"]
    assert by_words["results"][0]["matched_in"] == "line"
    assert (data_dir() / by_words["results"][0]["path"]).is_file(), (
        "a search hit carries the file an agent's own tools can open"
    )
    assert by_words["results"][0]["similarity"] == 1.0, (
        "the words are a sentence when they are all there is"
    )
    best = by_meaning["results"][0]
    assert best["key"] == "alpha" and best["similarity"] == 1.0
    assert "matched_in" not in best


@pytest.mark.asyncio
async def test_words_alone_reach_the_meaning_leg() -> None:
    """**The words are a sentence when they are all there is.**

    The keyword leg asks for every word at once, so a note holding only one of
    two words is found by neither word *list*; the meaning leg reads the joined
    words and finds it. `ToolStore.search` measured this routing at 23/36 to
    34-36, and the cabinet was the corpus where the words never reached it.
    """
    async with Client(cabinet()) as client:
        await ask(
            client, "note_write", subject="partial", content=f"a note about {WORD}"
        )
        answer = await payload(client, "cabinet_search", keywords=[WORD, OTHER])

    assert keys(answer["results"]) == ["partial"]
    assert answer["results"][0]["similarity"] is not None
    assert "matched_in" not in answer["results"][0], "the keyword leg found nothing"


@pytest.mark.asyncio
async def test_a_mark_is_about_what_the_row_shows() -> None:
    """**A mark the reader cannot check is not evidence.**

    `matched_in` is the one piece of a cabinet search that is certain rather
    than graded — the cosine is a measurement and the rank is an order, and this
    says "your words are *there*".  So "there" has to be the row the model is
    handed, and the scope it was decided against was not: the store tested
    `title + key + body[:400] + summary` while the answer printed `key` and
    `summary` *or* `body[:120]`.  A saved file whose words are only in its title
    was therefore marked "matched your words" beside a line that never showed a
    title, and a note whose words sit at character 300 was marked beside an
    excerpt that stops at 120.  Both are the same failure — a claim the reader
    cannot check — and both are answered `elsewhere in the document`, which is
    where those words really are.

    The answer is the row itself now, so the rule is the one it always was with
    a different thing under it: the title is *on* the row and the mark says so,
    and a word at character 300 of the body is still not, because the row shows
    the body's head and no more.
    """
    source = data_dir() / "attached.txt"
    source.write_text("nothing to do with the words\n", encoding="utf-8")
    # The word at 300, so the printed excerpt (the first 120) cannot show it.
    async with Client(cabinet()) as client:
        await ask(client, "file_save", paths=[str(source)], title="quarterly figures")
        await ask(client, "note_write", subject="deep", content=f"{'x' * 300} {WORD}")
        by_title = await payload(client, "cabinet_search", keywords=["quarterly"])
        by_tail = await payload(client, "cabinet_search", keywords=[WORD])

    assert by_title["results"][0]["title"] == "quarterly figures", "the title is shown"
    assert by_title["results"][0]["matched_in"] == "line"
    assert by_tail["results"][0]["matched_in"] == "rest", "character 300 is not shown"
    assert WORD not in by_tail["results"][0]["excerpt"]


@pytest.mark.asyncio
async def test_a_mark_is_decided_by_the_index_s_own_tokenizer() -> None:
    """**One grammar on both sides of the mark.**

    The store's half of "are the words here" was a containment test in Python
    over `textindex.normalize`d strings, and the index's half is
    `unicode61 remove_diacritics 2` — which folds `Café` to `cafe`, while
    `normalize` keeps the accent.  So a caller asking for `cafe` matched a note
    at the index, was tested against a copy of the printed text that still said
    `Café`, and was reported as having matched *elsewhere* with the word plainly
    on the line.  The printed text now goes through the index's own tokenizer,
    which is the only way the two can be the same rule.
    """
    async with Client(cabinet()) as client:
        await ask(
            client, "note_write", subject="spelling", content="A Café on the wall"
        )
        answer = await payload(client, "cabinet_search", keywords=["cafe"])

    assert answer["results"][0]["matched_in"] == "line", (
        "the index found it, so the row shows it"
    )


@pytest.mark.asyncio
async def test_the_open_pass_runs_on_another_thread() -> None:
    """**Opening a cabinet must not hold the loop while it rebuilds.**

    What `sync` can be asked to do is a whole-index rebuild — DDL, a
    delete-and-reindex of every row's keyword text, and an embed of every
    document with no vector — and it runs on the first call from an agent whose
    index is stale, which is to say while other agents are being served: on the
    loop it is the shared process answering nothing else until it finishes.
    Asserting the thread rather than the timing is deliberate: it is the
    mechanism, and it does not depend on how slow the machine is.
    """
    store = store_of(index_path("jack"))
    seen: dict[str, int] = {}
    stale = store._mark_stale
    batch = store._unembedded

    def spy_stale(*args: Any) -> bool:
        seen["stale"] = threading.get_ident()
        return stale(*args)

    def spy_batch(*args: Any) -> Any:
        seen["batch"] = threading.get_ident()
        return batch(*args)

    store._mark_stale = spy_stale  # type: ignore[method-assign]
    store._unembedded = spy_batch  # type: ignore[method-assign]
    seen["loop"] = threading.get_ident()
    await store.sync(StubEmbedder())

    assert seen["stale"] != seen["loop"], "the DDL and the vector rebuild"
    assert seen["batch"] != seen["loop"], "and the walk over the corpus"


@pytest.mark.asyncio
async def test_a_window_narrows_without_deciding() -> None:
    """A range removes rows from the page; it does not re-rank what is left."""
    async with Client(cabinet()) as client:
        await ask(client, "diary_write", content="old", date="2020-01-01")
        await ask(client, "diary_write", content="new", date="2030-01-01")
        windowed = await payload(
            client, "cabinet_search", kind=DIARY, since="2025-01-01"
        )

    assert keys(windowed["results"]) == ["2030-01-01"]


@pytest.mark.asyncio
async def test_a_day_axis_reads_a_datetime_bound_as_the_day_it_names() -> None:
    """**One day, named two ways, is one day.**

    `diary_list` promises "days at or before this", and a bound that carries a
    time names a day as surely as a date-only one does — but only the date-only
    bound was moved past its day, because that advance is written for a column
    holding a moment.  So `until=2026-10-07T12:00:00` cut `< '2026-10-07'` and
    dropped the very day it names, while `until=2026-10-07` kept it.  `since`
    truncated correctly, and that asymmetry is what made this a defect rather
    than a rule: a window whose two bounds were the same moment returned nothing
    at all.
    """
    async with Client(cabinet()) as client:
        for day in ("2026-10-05", "2026-10-06", "2026-10-07", "2026-10-08"):
            await ask(client, "diary_write", content=f"on {day}", date=day)
        by_day = await payload(client, "diary_list", until="2026-10-07")
        by_moment = await payload(client, "diary_list", until="2026-10-07T12:00:00")
        equal = await payload(
            client,
            "diary_list",
            since="2026-10-07T12:00:00",
            until="2026-10-07T12:00:00",
        )

    assert by_moment == by_day, "the same day named two ways is two answers"
    assert "2026-10-07" in keys(by_moment["entries"]), "the day the bound names is in"
    assert "2026-10-08" not in keys(by_moment["entries"])
    assert "2026-10-07" in keys(equal["entries"]), "a window of one day is that day"


@pytest.mark.asyncio
async def test_a_search_with_neither_input_browses() -> None:
    """Both empty is a browse rather than an empty answer, and it says so.

    A keyword that holds no *term* is the other half of the same question, and
    it is refused: the index would read an empty match as "every row", which is
    the browse a caller did not ask for.
    """
    async with Client(cabinet()) as client:
        await ask(client, "note_write", subject="one", content="x")
        browsed = await payload(client, "cabinet_search")
        with pytest.raises(ToolError, match="no search term"):
            await ask(client, "cabinet_search", keywords=["  "])

    assert keys(browsed["results"]) == ["one"]
    assert browsed["browsed"] is True
    assert browsed["best"] is None, "a browse measured nothing"
    assert browsed["confidence"] is None, "and judged nothing"
    assert browsed["limit"] == 20


@pytest.mark.asyncio
async def test_a_blank_keyword_does_not_throw_away_the_sentence() -> None:
    """**Two legs, and one having no term is not the other being absent.**

    `keywords: [""]` beside a real sentence used to raise `EmptyQuery` out of
    `match_expression`, which the tool answered as a refusal — so the meaning
    leg never ran.  The turn store already reads its two inputs this way; the
    cabinet now does too.
    """
    async with Client(cabinet()) as client:
        await ask(client, "note_write", subject="one", content="the migration plan")
        found = await payload(
            client,
            "cabinet_search",
            keywords=[""],
            sentences=["the migration plan"],
        )

    assert keys(found["results"]) == ["one"]
    assert found["browsed"] is False


@pytest.mark.asyncio
async def test_a_search_can_name_one_kind() -> None:
    """A filter narrows what is shown and never what is ranked."""
    async with Client(cabinet()) as client:
        await ask(client, "note_write", subject="same-word", content=WORD)
        await ask(client, "diary_write", content=WORD, date="2026-10-11")
        only_files = await payload(client, "cabinet_search", keywords=[WORD], kind=FILE)
        only_notes = await payload(client, "cabinet_search", keywords=[WORD], kind=NOTE)

    assert keys(only_notes["results"]) == ["same-word"]
    assert only_files["results"] == [], "a filter that matched nothing is an empty page"
    assert only_files["browsed"] is False, "and it was a search, not a browse"


@pytest.mark.asyncio
async def test_a_notes_day_and_reports_text_is_what_the_meaning_leg_ranks() -> None:
    """**The three agent-written kinds put their file's whole body in the
    vector index.**

    A note, a diary day and a report are one corpus, and the semantic leg ranks
    each by its own text — not by its title, its key or its path.  A saved file
    has no vector: it is found by its words (title, path, summary) through the
    keyword leg.
    """
    async with Client(cabinet()) as client:
        await ask(client, "note_write", subject="n", content="工具")
        await ask(client, "diary_write", date="2026-10-11", content=OTHER)
        await ask(client, "report_write", title="r", content=WORD)
        found = {
            word: await payload(client, "cabinet_search", sentences=[word], limit=1)
            for word in ("工具", OTHER, WORD)
        }

    for word, kind in (("工具", NOTE), (OTHER, DIARY), (WORD, REPORT)):
        best = found[word]["results"][0]
        assert (best["kind"], best["similarity"]) == (kind, 1.0), word


@pytest.mark.asyncio
async def test_a_search_answer_without_results_is_not_nothing_matched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**A search answer that cannot be read is not a search that found nothing.**

    An answer with no `results` key used to render as the same "Nothing matched"
    a real miss produces, and that is a verdict a model acts on rather than a
    failure it retries (SDD Appendix C, "a failure is not a verdict").  Only a
    *readable* empty list may say it; anything else fails the call.
    """

    async def no_results(self: CabinetStore, **_: Any) -> dict[str, Any]:
        return {"rows": []}

    monkeypatch.setattr(CabinetStore, "search", no_results)

    async with Client(cabinet()) as client:
        with pytest.raises(ToolError, match="results"):
            await ask(client, "cabinet_search", keywords=[WORD])


@pytest.mark.asyncio
async def test_a_file_summary_is_keyword_text_and_never_a_vector() -> None:
    """**A saved file has no vector.**  Its summary is found by the keyword leg,
    and the meaning leg — which covers only note, diary and report — does not
    return it at all."""
    source = data_dir() / "spec.txt"
    source.write_text("body text\n", encoding="utf-8")

    async with Client(cabinet()) as client:
        await ask(client, "file_save", paths=[str(source)], title="spec sheet")
        written = await payload(
            client,
            "cabinet_summarize",
            kind=FILE,
            key="documents/spec.txt",
            summary=f"about {OTHER}",
        )
        by_words = await payload(client, "cabinet_search", keywords=[OTHER])
        by_meaning = await payload(client, "cabinet_search", sentences=[OTHER])

    assert written["summary"] == f"about {OTHER}"
    assert written["path"] == "agents/jack/cabinet/documents/spec.txt"
    assert [row["key"] for row in by_words["results"]] == ["documents/spec.txt"]
    assert "similarity" not in by_words["results"][0], "a file has no vector"
    assert by_meaning["results"] == [], "the meaning leg does not cover files"


@pytest.mark.asyncio
async def test_a_path_from_a_model_cannot_leave_the_cabinet() -> None:
    """**A model writes these paths**, so the boundary is the point.

    The row lookup refuses a name the cabinet does not hold before anything is
    opened, and `resolve` refuses one that escapes even if a row somehow names
    it — two answers to the same question, and this is the second.
    """
    from slife2.plugins.cabinet.store import resolve

    with pytest.raises(ValueError, match="not inside the cabinet"):
        resolve(bag(), "../slife2.yaml")

    async with Client(cabinet()) as client:
        with pytest.raises(ToolError, match="no saved file"):
            await ask(client, "file_read", path="../../slife2.yaml")


# --- the store, on its own ----------------------------------------------------


def test_one_table_holds_six_kinds_and_one_corpus(tmp_path: Path) -> None:
    """Six kinds are six values of a column; the four corpus kinds share a rowid.

    One table also means no view to union and no synthesised global id out of a
    per-kind offset for the fusion to rank: a corpus row's rowid *is* its corpus
    id — and the FTS table is written in the same transaction as the row, which
    is why there is no trigger anywhere.
    """
    store = store_of(tmp_path / ".index.db")
    with store._connect() as connection:
        tables = {
            str(row["name"])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','view')"
            )
        }
        triggers = connection.execute(
            "SELECT COUNT(*) AS n FROM sqlite_master WHERE type = 'trigger'"
        ).fetchone()["n"]

    assert "cabinet_doc" in tables
    assert "cabinet_fts" in tables
    assert "cabinet_docs" not in tables, "no view: the kinds are a column"
    assert int(triggers) == 0, "the index is written with the row, not by a trigger"


def test_an_orphan_file_is_never_mistaken_for_the_source() -> None:
    """`unique_path` is what makes a saved file's key its path.

    Two documents called `report.pdf` are two documents; the second gets a
    different key rather than overwriting the first.
    """
    target = unique_path(bag() / "documents", "report.pdf")
    target.write_bytes(b"x")
    second = unique_path(bag() / "documents", "report.pdf")

    assert target.name == "report.pdf"
    assert second.name == "report-2.pdf"


def test_a_slug_keeps_what_a_person_reads_and_never_collides_silently() -> None:
    """A mirror is browsed by a person, so a Chinese subject keeps its name."""
    assert slug("会议 记录/2026") == "会议-记录-2026"
    assert slug("///").startswith("doc-"), "a name with no word in it is still a name"


@pytest.mark.asyncio
async def test_a_file_is_not_vectorized() -> None:
    """**A saved file is keyword-only.**  Its bytes are never embedded.

    A file's size is not the agent's to control, so meaning search over files
    is deferred until a RAG pass exists; the rule is the kind's (`Spec`), and a
    write of a file places no chunk however much text it is handed.
    """
    store = store_of(index_path("jack"))
    await store.sync(StubEmbedder())
    await store.write(
        FILE,
        "documents/spec.txt",
        text="words the meaning leg must not see",
        file_path="documents/spec.txt",
        title="spec sheet",
        embedder=StubEmbedder(),
    )
    with store._connect() as connection:
        chunks = connection.execute(
            "SELECT COUNT(*) AS n FROM cabinet_chunk"
        ).fetchone()["n"]
    assert int(chunks) == 0, "the meaning leg covers the agent-written kinds only"


def test_a_category_says_what_a_file_is_only_when_it_knows() -> None:
    assert category_for("a.png") == "images"
    assert category_for("a.PDF") == "documents"
    assert category_for("Makefile") == "other"
    assert category_for("a.zzz") == "other"


def test_the_head_decides_the_encoding_or_renders_the_bytes() -> None:
    """The sniff names an encoding; a file with no text is shown as its bytes.

    The same sniff decides how a loaded and a streamed reader see the file, so
    the two cannot disagree about what its text is.
    """
    assert _head_encoding(b"plain ascii\n") == "utf-8"
    assert _head_encoding(b"\x00\x01\x02") == "binary"
    assert _binary_text(b"\x00\x01\x02") == r"\x00\x01\x02"
    assert _head_encoding("记录\n".encode("utf-16")) == "utf-16"
    assert _head_encoding("记录\n".encode("gb18030")) == "gb18030"


@pytest.mark.asyncio
async def test_sync_embeds_every_document_and_not_one_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The loop `embed_missing`'s docstring promises lives in `sync`.**

    `embed_missing` is bounded per call, so a `sync` that called it once would
    leave every document past the first batch without a vector — and say so
    exactly once, at open, after which the plugin's `synced` set means nothing
    tries again for the life of the process.  A cabinet bigger than one batch
    would then answer meaning queries about part of its corpus and report itself
    ready.
    """
    monkeypatch.setattr(cabinet_store, "SYNC_BATCH", 1)
    store = store_of(index_path("jack"))
    embedder = StubEmbedder()
    await store.sync(embedder)
    for index in range(3):
        await store.write(NOTE, f"n{index}", text=f"body {index}", embedder=embedder)
    with store._connect() as connection:
        # The state a changed embedding model leaves: rows, no vectors.  The
        # rebuild clears all three tables, and the third is the one that says
        # what the pass has already tried — clearing only the first two would
        # leave every document marked done.
        connection.execute("DELETE FROM cabinet_vec")
        connection.execute("DELETE FROM cabinet_chunk")
        connection.execute("DELETE FROM cabinet_embedded")

    status = await store.sync(embedder)

    assert status["ready"] is True, status["problems"]
    with store._connect() as connection:
        chunks = connection.execute(
            "SELECT COUNT(*) AS n FROM cabinet_chunk"
        ).fetchone()["n"]
    assert int(chunks) == 3, "every document, not the first batch"


@pytest.mark.asyncio
async def test_sync_ends_with_a_document_that_has_nothing_to_embed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**A document with nothing to embed is not one to try again.**

    It places no chunk and never will, so a pass whose question is "has it a
    chunk?" hands it back for ever — and `sync` loops over exactly that
    question, so the plugin spent its whole life in `embed_missing` before it
    answered anything.  The question is "have we tried", and what answers it is
    a marker rather than a chunk.
    """
    monkeypatch.setattr(cabinet_store, "SYNC_BATCH", 1)
    store = store_of(index_path("jack"))
    embedder = StubEmbedder()
    await store.sync(embedder)
    await store.write(NOTE, "empty", text="", embedder=embedder)

    status = await asyncio.wait_for(
        store.sync(embedder),
        timeout=5.0,  # timeouts: the value this test is built around, not a budget
    )  # timeouts: the value this test is built around, not a budget

    assert status["ready"] is True, status["problems"]


@pytest.mark.asyncio
async def test_a_category_is_one_folder_name() -> None:
    """**The guard has to see what the filesystem will see.**

    `./notes`, `notes/` and (on a case-insensitive filesystem) `NOTES` all name
    the notes directory once a path is normalised, so a guard comparing the raw
    string against the reserved set let them through — and the file a model saved
    landed among the notes' own mirrors, listed by `file_list(category="notes")`
    as if it were one of them.  The question asked first is therefore "is this one
    name at all", and the reserved check is asked of the component that would
    really be created.
    """
    source = data_dir() / "report.txt"
    source.write_bytes(b"x")
    async with Client(cabinet()) as client:
        for category in ("./documents", "documents/", "NOTES", "a/b"):
            answer = await payload(
                client, "file_save", paths=[str(source)], category=category
            )
            assert answer["saved"] == [], category
            error = answer["failed"][0]["error"]
            assert "not one folder name" in error or (
                "cannot be filed under it" in error
            ), category
    assert not (bag() / "notes").exists() or not list((bag() / "notes").glob("*.txt"))


@pytest.mark.asyncio
async def test_a_reserved_category_cannot_be_reached_by_another_spelling() -> None:
    """`dumps` is a cabinet mirror like `notes`, and a trailing dot is the notes
    directory once Windows normalises the component.  Both must be refused, or a
    saved file lands among the mirrors — and a file filed under `dumps` is silently
    overwritten by the next `dump_save` whose mirror stem matches its name."""
    source = data_dir() / "report.txt"
    source.write_bytes(b"x")
    async with Client(cabinet()) as client:
        for category in ("dumps", "notes.", "DIARY."):
            answer = await payload(
                client, "file_save", paths=[str(source)], category=category
            )
            assert answer["saved"] == [], category
            assert "cannot be filed under it" in answer["failed"][0]["error"], category


def test_the_reserved_categories_are_the_cabinets_own_directories() -> None:
    """**The guard is derived from the one place that owns the directories.**

    The mirror dirs are `SPECS`' and the image kind's bytes dir is `PICTURES_DIR`;
    a hand-written set would silently stop guarding a directory the moment a
    mirror was renamed.  The set's meaning is unchanged — the four mirrors and
    `pictures` — but it now moves with the facts it guards.
    """
    assert cabinet_server.RESERVED_CATEGORIES == frozenset(
        {spec.mirror for spec in cabinet_store.SPECS.values() if spec.mirror}
        | {cabinet_store.PICTURES_DIR}
    )
    assert cabinet_server.RESERVED_CATEGORIES == {
        "notes",
        "diary",
        "reports",
        "dumps",
        "pictures",
    }


# --- the rules the store keeps when nobody is watching ------------------------


def test_a_mirror_is_a_function_of_the_key_and_not_of_its_slug() -> None:
    """**Two keys can never share one file**, which the slug alone cannot say.

    `slug` is what a person reads in a directory listing and it is many-to-one
    on purpose: `a b` and `a/b` both reduce to `a-b`.  A mirror path derived
    from it therefore collided exactly where the keys did, which is the failure
    the stored `mirror` column was documented to prevent — the second note
    replaced the first's markdown, and a remove of either one unlinked the
    other's file.
    """
    assert cabinet_store.mirror_stem("python") == "python", "the readable case stays"
    assert slug("a b") == slug("a/b") == "a-b", "what the slug is, and is not"
    assert cabinet_store.mirror_stem("a b") != cabinet_store.mirror_stem("a/b")
    assert cabinet_store.mirror_stem("a b") == cabinet_store.mirror_stem("a b")
    # A plain stem can hold nothing but word characters and dashes, so the
    # digest's `~` is what makes the two families of name disjoint rather than
    # merely unlikely to meet.
    assert "~" in cabinet_store.mirror_stem("a b")
    assert cabinet_store.mirror_stem("2026-10-11") == "2026-10-11", "a day is a day"


def test_two_keys_that_differ_only_by_case_are_two_paths() -> None:
    """**A path is not a string, and the readable stem was chosen as one.**

    `Readme` and `readme` both satisfy `slug(key) == key`, so both took the
    readable half of `mirror_stem` — and on the filesystems this runs on
    (Windows, macOS) those are one file: the second write replaced the first's
    markdown while both rows stayed correct, and `note_remove` of either one
    unlinked the other's file.  That is verbatim the failure the digest exists
    to prevent, arriving through the one door the digest did not cover, which is
    why a readable stem now requires the key to be *already* spelled the way a
    case-insensitive lookup of it resolves.

    Asserted as the invariant the fix establishes — no two distinct keys may
    fold to one path — and not as what this machine's filesystem does with them:
    its own answer is the one that cannot be trusted here, since an Ubuntu
    runner keeps both files and sees the bug as green.
    """
    for one, other in [
        ("Readme", "readme"),
        ("Python", "python"),
        ("A-B", "a-b"),
        ("Notas de reunión", "notas de reunión"),
    ]:
        first = cabinet_store.mirror_stem(one)
        second = cabinet_store.mirror_stem(other)
        assert first != second, (one, other)
        assert first.casefold() != second.casefold(), (one, other)
    assert cabinet_store.mirror_stem("readme") == "readme", (
        "the canonical spelling keeps the readable name"
    )
    assert cabinet_store.mirror_stem("会议记录") == "会议记录", (
        "and a key with no case in it at all"
    )


@pytest.mark.asyncio
async def test_two_subjects_that_slugify_alike_are_two_files() -> None:
    """The end-to-end half of the rule above, including the remove.

    `note_remove` unlinks the path the *row* holds, so with one shared file a
    remove of one subject deleted the other's markdown — a document that exists
    and cannot be read, from a call about a different one.
    """
    store = store_of(index_path("jack"))
    embedder = StubEmbedder()
    await store.sync(embedder)
    await store.write(NOTE, "a b", text="first", embedder=embedder)
    await store.write(NOTE, "a/b", text="second", embedder=embedder)
    first = store.get(NOTE, "a b")
    second = store.get(NOTE, "a/b")
    assert first is not None and second is not None

    assert first["mirror"] != second["mirror"]
    assert (bag() / first["mirror"]).read_text(encoding="utf-8") == "first"
    assert (bag() / second["mirror"]).read_text(encoding="utf-8") == "second"

    await store.remove(NOTE, "a b")

    assert not (bag() / first["mirror"]).exists()
    assert (bag() / second["mirror"]).exists(), "the other note's file is not the one"


@pytest.mark.asyncio
async def test_a_mirror_the_filesystem_refuses_rolls_the_create_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The row commits only after its file is in place.**

    A mirror held open by an editor (Windows refuses the replace) used to fail
    after the row, its keyword text and its vectors had committed — a call that
    reported failure over a note that existed, and every retry refused with
    "already a note".  The mirror is written inside the row's transaction now,
    so the refusal takes the whole write back and the create can be retried.
    """
    store = store_of(index_path("jack"))
    embedder = StubEmbedder()
    await store.sync(embedder)
    real = cabinet_store._write_mirror

    def held_open(root: Path, relative: str, text: str) -> None:
        raise PermissionError(relative)

    monkeypatch.setattr(cabinet_store, "_write_mirror", held_open)
    with pytest.raises(PermissionError):
        await store.write(NOTE, "locked", text="first", embedder=embedder)

    assert store.get(NOTE, "locked") is None, "the row went back with the file"
    with store._connect() as connection:
        for table in ("cabinet_doc", "cabinet_fts", "cabinet_chunk"):
            count = connection.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
            assert int(count["n"]) == 0, f"no {table} row survived the refused mirror"

    monkeypatch.setattr(cabinet_store, "_write_mirror", real)
    written = await store.write(NOTE, "locked", text="second", embedder=embedder)
    assert written is not None, "the create is not lost to a retry"
    assert (bag() / str(written["mirror"])).read_text(encoding="utf-8") == "second"


@pytest.mark.asyncio
async def test_a_mirror_the_filesystem_refuses_keeps_the_update_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**A refused replacement leaves the old document, row, index and file.**

    The update replaces the row, the keyword text and the vectors before the
    mirror is written; rolling it all back is what keeps the old row from
    naming the new file or the new row from naming the old one — the two
    disagreements the failure used to leave behind.  A create has no old
    document to keep, which is why this half is a test of its own.
    """
    store = store_of(index_path("jack"))
    embedder = StubEmbedder()
    await store.sync(embedder)
    first = await store.write(NOTE, "mutable", text="first", embedder=embedder)
    assert first is not None

    def held_open(root: Path, relative: str, text: str) -> None:
        raise PermissionError(relative)

    monkeypatch.setattr(cabinet_store, "_write_mirror", held_open)
    with pytest.raises(PermissionError):
        await store.write(
            NOTE, "mutable", mode=REPLACE, text="second", embedder=embedder
        )

    kept = store.get(NOTE, "mutable")
    assert kept is not None
    assert store.text_of(kept) == "first", "the old text is still the document"
    with store._connect() as connection:
        indexed = connection.execute(
            "SELECT search FROM cabinet_fts WHERE rowid = ?", (int(kept["id"]),)
        ).fetchone()["search"]
    assert "first" in indexed and "second" not in indexed, "the index rolled back too"


@pytest.mark.asyncio
async def test_a_refused_unlink_refuses_the_remove_and_keeps_the_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The file goes inside the remove's transaction, before the commit.**

    The stem is a function of the key, so a concurrent re-create of the same key
    lands on the same file — unlinking after the commit deleted the live
    successor's file.  Inside the transaction, a filesystem that refuses the
    unlink (an editor holding the file open) rolls the whole remove back: the
    row, its keyword text and its file are all still there, and the remove can be
    retried once the file is let go.
    """
    store = store_of(index_path("jack"))
    embedder = StubEmbedder()
    await store.sync(embedder)
    written = await store.write(NOTE, "held", text="body", embedder=embedder)
    assert written is not None
    mirror = bag() / str(written["mirror"])
    assert mirror.is_file()

    def refused(path: Path) -> None:
        raise PermissionError(path)

    monkeypatch.setattr(cabinet_store, "_unlink_document", refused)
    with pytest.raises(PermissionError):
        await store.remove(NOTE, "held")

    kept = store.get(NOTE, "held")
    assert kept is not None, "the row went back with the refused unlink"
    assert mirror.is_file(), "the file was never unlinked"
    assert store.text_of(kept) == "body"
    with store._connect() as connection:
        indexed = connection.execute(
            "SELECT COUNT(*) AS n FROM cabinet_fts WHERE rowid = ?", (int(kept["id"]),)
        ).fetchone()["n"]
    assert int(indexed) == 1, "the keyword text rolled back too"


@pytest.mark.asyncio
async def test_a_file_summary_is_keyword_text_and_needs_no_embedding() -> None:
    """**A saved file has no vector.**  A summary is written and indexed as
    words, and `annotate` does not ask the embedding model at all.

    The vectorized documents are the agent-written ones — note, diary, report —
    and their vector is the body's file, which a summary does not change.
    """
    store = store_of(index_path("jack"))
    await store.sync(StubEmbedder())
    await store.write(
        FILE,
        "documents/spec.txt",
        text="",
        file_path="documents/spec.txt",
        title="spec sheet",
        embedder=StubEmbedder(),
    )
    after = await store.annotate(FILE, "documents/spec.txt", summary="about needleword")

    assert after is not None
    assert after["summary"] == "about needleword"
    with store._connect() as connection:
        indexed = connection.execute(
            "SELECT search FROM cabinet_fts WHERE rowid = ?", (int(after["id"]),)
        ).fetchone()["search"]
    assert "needleword" in indexed, "the summary is keyword text"


@pytest.mark.asyncio
async def test_annotate_reads_and_writes_under_one_write_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The summary is composed and written in one transaction.**

    The row and its body were read on one connection and the summary written on
    another, so a concurrent update or remove could land between them — the
    older body's keyword text overwriting the newer, or an orphan index entry
    over a removed row.  The read now happens inside the write transaction:
    while annotate is between its read and its write, a second writer cannot
    take the lock.
    """
    store = store_of(index_path("jack"))
    await store.sync(StubEmbedder())
    await store.write(NOTE, "locked", text="first", embedder=StubEmbedder())

    read_done = threading.Event()
    resume = threading.Event()
    real = cabinet_store.CabinetStore._index_text

    def paused(self, row):
        found = real(self, row)
        read_done.set()
        resume.wait(timeout=5.0)  # timeouts: a hang guard, not a budget
        return found

    monkeypatch.setattr(cabinet_store.CabinetStore, "_index_text", paused)
    result: dict[str, Any] = {}

    def run() -> None:
        result["row"] = asyncio.run(store.annotate(NOTE, "locked", summary="about it"))

    thread = threading.Thread(target=run)
    thread.start()
    try:
        assert read_done.wait(timeout=5.0)  # timeouts: a hang guard, not a budget
        # annotate is between its read and its write, holding the write lock: a
        # second writer cannot begin.  (The two-connection code held no lock
        # here, and this BEGIN IMMEDIATE succeeded.)
        other = connect_to(store.path)
        try:
            other.execute("PRAGMA busy_timeout=50")
            with pytest.raises(sqlite3.OperationalError):
                other.execute("BEGIN IMMEDIATE")
        finally:
            other.close()
    finally:
        resume.set()
        thread.join(timeout=5.0)  # timeouts: a hang guard, not a budget

    assert result["row"] is not None
    assert result["row"]["summary"] == "about it"


@pytest.mark.asyncio
async def test_sync_reports_a_document_the_index_has_no_vector_for() -> None:
    """**`ready` is not "the pass ran"**: a hole it cannot reach is named.

    `cabinet_embedded` is what stops a document being selected again, so a
    document the pass finished with and the index does not hold is *permanent*
    — no later `sync` will embed it.  The store answered `ready: True` over
    exactly that state, and `cabinet.py` logs `problems` on startup for the one
    it is about to serve anyway.
    """
    store = store_of(index_path("jack"))
    embedder = StubEmbedder()
    await store.sync(embedder)
    await store.write(NOTE, "hole", text="something to embed", embedder=embedder)
    with store._connect() as connection:
        # The state a failed placement leaves: tried, and nothing in the index.
        connection.execute("DELETE FROM cabinet_chunk")

    status = await store.sync(embedder)

    assert status["ready"] is False
    assert status["problems"] == ["1 of 1 documents have no vector"]
    assert status["documents"] == 1


@pytest.mark.asyncio
async def test_a_failed_index_rebuild_leaves_the_vectors_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rebuild is one transaction, because SQLite does not roll DDL back.

    A `DROP TABLE` in autocommit with the rest of the rebuild inside the
    transaction leaves a `CREATE` that failed having taken `cabinet_vec` with
    it, the `DELETE`s rolled back — chunk rows naming a table that is not there
    — and the recorded identity still describing the old index, which is a state
    nothing can detect or repair.

    The rebuild is `slife2.libs.store.index.rebuild_vector_index`, shared with the turn
    store and the catalogue, so the seam the failure is injected at is that
    module's: `cabinet_store` no longer owns the statement that can fail.
    """

    def explode(*args: Any, **kwargs: Any) -> str:
        raise RuntimeError("no DDL for you")

    store = store_of(index_path("jack"))
    embedder = StubEmbedder()
    await store.sync(embedder)
    await store.write(NOTE, "one", text="some text", embedder=embedder)
    monkeypatch.setattr("slife2.libs.store.index.vector_ddl", explode)

    with pytest.raises(RuntimeError, match="no DDL for you"):
        await store.sync(StubEmbedder(identity="stub:two"))

    with store._connect() as connection:
        assert table_exists(connection, "cabinet_vec"), "the old index is still here"
        chunks = connection.execute(
            "SELECT COUNT(*) AS n FROM cabinet_chunk"
        ).fetchone()["n"]
    assert int(chunks) == 1


@pytest.mark.asyncio
async def test_two_writes_of_one_key_make_one_document() -> None:
    """**One key, one document**: the create that loses the race writes nothing.

    Both callers can pass the "does this key exist" question before either
    writes, and the database's uniqueness is what decides between them.  The
    loser answers `None` and the winner's body is the whole document — there is
    no second entry to lose, because a write is a create.
    """
    store = store_of(index_path("jack"))
    embedder = StubEmbedder()
    await store.sync(embedder)
    day = "2026-10-11"

    first, second = await asyncio.gather(
        store.write(DIARY, day, text="morning", embedder=embedder),
        store.write(DIARY, day, text="evening", embedder=embedder),
    )

    assert (first is None) != (second is None), "exactly one create won"
    row = store.get(DIARY, day)
    assert row is not None and "body" not in row, "the text is not in the row"
    mirror = (bag() / row["mirror"]).read_text(encoding="utf-8")
    assert mirror in ("morning", "evening"), "the file is the document, whole"


@pytest.mark.asyncio
async def test_a_folder_filter_matches_only_the_folder_named() -> None:
    """`LIKE` reads `_` as "any character", so the filter was not its own query.

    `file_list(category="my_notes")` also answered about `myXnotes`, and a `%`
    matched every folder there is — bound parameters, so never injection, and a
    listing that answered about a folder nobody asked for.
    """
    store = store_of(index_path("jack"))
    embedder = StubEmbedder()
    await store.sync(embedder)
    for path in ("my_notes/one.txt", "myXnotes/two.txt", "other/three.txt"):
        await store.write(FILE, path, file_path=path, embedder=embedder)

    named = store.listing(FILE, category="my_notes")

    assert [entry["key"] for entry in named["entries"]] == ["my_notes/one.txt"]
    assert store.listing(FILE, category="%")["total"] == 0
    assert store.listing(FILE, category="my_notes")["total"] == 1


@pytest.mark.asyncio
async def test_a_search_does_not_cap_the_shortlist_it_hands_to_sql(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**`MAX_SQL_VARS` is a binding limit, not a depth cap.**

    The union is built from every sentence's meaning leg and the keyword leg;
    the query that reads its rows binds one value per id and already chunks
    them (`rows_in_order`).  Truncating the union where it was built hid rows
    behind the caller's filters — an `unloaded_only` search could be empty while
    a match existed — so the page, not the binding number, is what bounds the
    answer.  The cap is small here to make the property visible on five rows.
    """
    monkeypatch.setattr(store_index, "MAX_SQL_VARS", 2)
    store = store_of(index_path("jack"))
    embedder = StubEmbedder()
    await store.sync(embedder)
    for index in range(5):
        await store.write(NOTE, f"n{index}", text=WORD, embedder=embedder)

    answer = await store.search(keywords=[WORD], embedder=embedder)

    assert len(answer["results"]) == 5, "the page, not the binding cap"


# --- the dump, and the two readers that have to stay inside the budget --------
#
#  A dump is the kind no model-facing tool of this plugin writes: the harness
#  calls `dump_save` directly, keeping a tool output that was too large for the
#  conversation whole, and writes a marked head into the conversation instead.
#  `dump_read` and `dump_grep` are how a model gets the part the head did not
#  carry — and the property these tests are about is that their answers cannot
#  out-run the head, because a reader that could would be feeding the thing
#  that truncates results.


def dump_body(lines: int = 4000, *, every: int = 0) -> str:
    """One tool output, as the harness would have saved it."""
    return "\n".join(
        f"line {number} of a tool output"
        + (" MARKER" if every and number % every == 0 else "")
        for number in range(1, lines + 1)
    )


async def save_dump(call: str, body: str) -> None:
    """A dump written the way the harness will write one — through the store.

    Nothing of the plugin's writes this kind (that is the point of it: the write
    is the harness's move, not a model's), so the reader is driven here against
    a row put there the way the harness's own call will put it.
    """
    store = store_of(index_path("jack"))
    embedder = StubEmbedder()
    await store.sync(embedder)
    await store.write(DUMP, call, mode=UPSERT, text=body, embedder=embedder)


@pytest.mark.asyncio
async def test_dump_save_answers_the_files_size_and_a_relative_path() -> None:
    """**The two things a marker needs, without counting the text.**

    The size is the mirror file's, one `stat`; the path is relative to the
    data directory, so the marker survives moving the home.
    """
    async with Client(cabinet()) as client:
        answer = await payload(client, "dump_save", call="call_save", output="hello")

    assert answer["path"] == "agents/jack/cabinet/dumps/call_save.md"
    assert answer["size"] == (data_dir() / answer["path"]).stat().st_size
    assert "chars" not in answer


@pytest.mark.asyncio
async def test_a_dump_read_never_returns_more_than_the_budget() -> None:
    """**The property the arrangement rests on**, and not a nicety.

    A reader of ours handing back more than `messages.tool_result.bytes` would be one
    system at both ends of a loop: the harness truncates a result, the model
    reads it back, and the truncation fires again on our own tool's answer.  So
    the bound is on the whole answer — envelope included, which is why the
    budget is checked here rather than the lines alone.
    """
    body = dump_body()
    await save_dump("call_big", body)
    tight = with_tool_result(load(), bytes=2_048)

    async with Client(build_server(tight, embedder=StubEmbedder())) as client:
        answer = await ask(client, "dump_read", call="call_big")

    assert text_size(answer) <= 2_048
    window = json.loads(answer)
    shown = window["text"].splitlines()
    assert shown[0].endswith("line 1 of a tool output"), (
        "it starts where it was asked to"
    )
    assert window["lines"] == 4000
    assert window["chars"] == len(body)
    assert window["path"] == "agents/jack/cabinet/dumps/call_big.md"
    assert window["next"] == len(shown) + 1, "the next window starts where this stopped"


@pytest.mark.asyncio
async def test_a_budget_edit_reaches_the_next_dump_read() -> None:
    """**The reader's budget is read per call, not captured at boot.**

    The harness reads `messages.tool_result.bytes` live, and the reader's cap and that
    budget are one number.  A cabinet that captured the boot snapshot would
    diverge from it after an operator edit until a restart — the reader handing
    back more (or less) than the budget.  The source seam is what makes the
    reader follow the file on the next call.
    """
    await save_dump("call_live", dump_body())
    live = with_tool_result(load(), bytes=2_048)

    def source() -> Any:
        return live

    async with Client(
        build_server(load(), embedder=StubEmbedder(), source=source)
    ) as client:
        tight = await ask(client, "dump_read", call="call_live")
        # An operator raises the budget; the next read follows without a restart.
        live = with_tool_result(live, bytes=8_192)
        wider = await ask(client, "dump_read", call="call_live")

    assert text_size(tight) <= 2_048
    assert 2_048 < text_size(wider) <= 8_192


@pytest.mark.asyncio
async def test_a_window_says_where_the_next_one_starts_and_it_is_there() -> None:
    """A page is only a page if the address it names resolves to the next one."""
    await save_dump("call_page", dump_body())

    async with Client(cabinet()) as client:
        first = await payload(client, "dump_read", call="call_page")
        assert first["next"] > 1, first
        second = await payload(
            client, "dump_read", call="call_page", offset=first["next"]
        )

    last = [int(n) for n in re.findall(r"^\s*(\d+)", first["text"], flags=re.M)][-1]
    assert last + 1 == first["next"], "the next window starts where this one stopped"
    assert f"line {first['next']} of a tool output" in second["text"]
    assert "line 1 of a tool output" not in second["text"]


@pytest.mark.asyncio
async def test_a_dump_with_no_useful_lines_is_read_by_character() -> None:
    """**The mode a file that is not organized in lines is read in.**

    A minified document or one long record has one line, far larger than the
    window.  Character mode reads a contiguous slice and answers the offset the
    next one starts at.
    """
    body = "0123456789" * 6000
    await save_dump("call_one_line", body)

    async with Client(cabinet()) as client:
        first = await payload(
            client, "dump_read", call="call_one_line", mode="char", limit=100
        )
        second = await payload(
            client,
            "dump_read",
            call="call_one_line",
            mode="char",
            offset=first["next"],
            limit=100,
        )
        tail = await payload(
            client, "dump_read", call="call_one_line", mode="char", offset=-10
        )

    assert "lines" not in first, "char mode does not scan the file for a count"
    assert first["chars"] == len(body)
    assert first["text"] == body[:100], "zero is the first character"
    assert first["next"] == 100
    assert second["text"] == body[100:200]
    assert tail["text"] == body[-10:]
    assert "next" not in tail, "the last window has nowhere further to read"


@pytest.mark.asyncio
async def test_a_line_too_large_for_the_window_names_char_mode() -> None:
    """The line reader refuses the one output it cannot show, and says which
    reader can — with the character offset and the file the bytes are in."""
    await save_dump("call_one", "x" * 60000)

    async with Client(cabinet()) as client:
        with pytest.raises(ToolError) as refused:
            await ask(client, "dump_read", call="call_one")

    assert "longer than" in str(refused.value)
    assert 'mode="char"' in str(refused.value)
    assert "offset=0" in str(refused.value), "the line starts at character zero"
    assert "dumps" in str(refused.value), "and the refusal names where the bytes are"


@pytest.mark.asyncio
async def test_a_grep_match_answers_both_addresses() -> None:
    """A match names its line and its character, so either reader can follow."""
    body = "alpha\nbeta marker\ngamma"
    await save_dump("call_both", body)

    async with Client(cabinet()) as client:
        found = await payload(client, "dump_grep", call="call_both", pattern="marker")
        by_char = await payload(
            client,
            "dump_read",
            call="call_both",
            mode="char",
            offset=found["matches"][0]["char"],
            limit=6,
        )
        by_line = await payload(
            client,
            "dump_read",
            call="call_both",
            offset=found["matches"][0]["line"],
            limit=1,
        )

    assert found["matched"] == 1
    assert found["matches"][0] == {
        "line": 2,
        "char": body.index("marker"),
        "text": "beta marker",
    }
    assert by_char["text"] == "marker"
    assert by_line["text"].endswith("beta marker")


@pytest.mark.asyncio
async def test_a_casefold_that_changes_width_still_answers_the_original_address():
    """**A folded match is not an original offset.**

    `ß` casefolds to two characters, so a match found in the folded line sits
    one place later in the real one.  The character address is what the caller
    passes to `dump_read mode="char"`, so a late offset makes the reader start
    inside the word it was sent to — the quiet kind of wrong this address
    exists to prevent.
    """
    body = "Straße ALPHA\n"
    await save_dump("call_casefold", body)

    async with Client(cabinet()) as client:
        found = await payload(
            client, "dump_grep", call="call_casefold", pattern="alpha"
        )
        at = found["matches"][0]["char"]
        read = await payload(
            client,
            "dump_read",
            call="call_casefold",
            mode="char",
            offset=at,
            limit=5,
        )

    assert at == body.index("ALPHA")
    assert read["text"] == "ALPHA"


@pytest.mark.asyncio
async def test_a_pattern_finds_lines_and_counts_them_across_the_whole_output() -> None:
    """A literal, case-insensitive match, and a count that is not just the page.

    The count is what tells a model whether to narrow the pattern or read on,
    so it is of the output rather than of what fitted — "640 of 4000" is a
    different instruction from "all 30".
    """
    await save_dump("call_grep", dump_body(3000, every=100))

    async with Client(cabinet()) as client:
        all_of_them = await payload(
            client, "dump_grep", call="call_grep", pattern="marker", limit=0
        )
        some = await payload(client, "dump_grep", call="call_grep", pattern="line")
        none = await payload(
            client, "dump_grep", call="call_grep", pattern="nothing here"
        )

    assert all_of_them["matched"] == 30, "the count is of the output, not the window"
    assert all_of_them["matches"][0]["text"].endswith(
        "line 100 of a tool output MARKER"
    )
    assert "next" not in all_of_them, (
        "every match fitted, so there is nowhere to read on"
    )
    assert some["matched"] == 3000, "a page of matches says how many there are"
    assert some["next"] > 1
    assert none["matched"] == 0 and none["matches"] == [], (
        "a pattern that found nothing"
    )


@pytest.mark.asyncio
async def test_a_grep_line_refusal_names_the_character_address() -> None:
    """A one-line dump has one line address and many match addresses.

    `offset=2` is a line refusal; it has to say that `char` is where matches are
    addressed, or the caller reads a correct sentence about the wrong axis.
    """
    await save_dump("call_line_only", "one line with marker and marker")

    async with Client(cabinet()) as client:
        with pytest.raises(ToolError) as refused:
            await payload(
                client, "dump_grep", call="call_line_only", pattern="marker", offset=2
            )
        with pytest.raises(ToolError) as read_refused:
            await payload(client, "dump_read", call="call_line_only", offset=2)

    message = str(refused.value)
    assert "not a line" in message
    assert "`char`" in message, "the refusal names the match address"
    assert "`next`" in message
    assert 'mode="char"' in str(read_refused.value)


@pytest.mark.asyncio
async def test_a_search_pages_ten_matches_by_default() -> None:
    """A high-frequency pattern gets a page, not the whole output.

    `limit` omitted is ten: `matched` says how many there are and `next` is
    where the rest starts, so a word that appears thousands of times cannot turn
    one grep into a dump of its own.
    """
    await save_dump("call_default_page", dump_body(300))

    async with Client(cabinet()) as client:
        first = await payload(
            client, "dump_grep", call="call_default_page", pattern="line"
        )
        rest = await payload(
            client,
            "dump_grep",
            call="call_default_page",
            pattern="line",
            char=first["next"],
        )

    assert first["matched"] == 300
    assert len(first["matches"]) == 10
    assert [match["line"] for match in first["matches"]] == list(range(1, 11))
    assert rest["matches"][0]["line"] == 11


@pytest.mark.asyncio
async def test_a_grep_page_names_the_next_match_by_character() -> None:
    """`next` is the next match's character, and passing it as `char` reads on.

    A line number cannot name which of several matches sharing a line comes
    next, so the page continues by character — even when every match happens to
    be on a line of its own.
    """
    await save_dump("call_page_matches", dump_body(300))

    async with Client(cabinet()) as client:
        first = await payload(
            client, "dump_grep", call="call_page_matches", pattern="line", limit=5
        )
        second = await payload(
            client,
            "dump_grep",
            call="call_page_matches",
            pattern="line",
            char=first["next"],
            limit=5,
        )

    assert first["matched"] == 300
    assert [match["line"] for match in first["matches"]] == [1, 2, 3, 4, 5]
    assert first["next"] > first["matches"][-1]["char"], "the address moves on"
    assert [match["line"] for match in second["matches"]] == [6, 7, 8, 9, 10]


@pytest.mark.asyncio
async def test_every_occurrence_on_one_line_is_a_match() -> None:
    """A minified dump is one line, and every hit in it is its own match.

    A scan that answered once per line made every occurrence after the first
    invisible, and `limit` could not page what the scan never collected.
    """
    body = "alpha marker beta marker gamma marker"
    await save_dump("call_many_matches", body)

    async with Client(cabinet()) as client:
        all_of_them = await payload(
            client, "dump_grep", call="call_many_matches", pattern="marker"
        )
        first = await payload(
            client, "dump_grep", call="call_many_matches", pattern="marker", limit=2
        )
        rest = await payload(
            client,
            "dump_grep",
            call="call_many_matches",
            pattern="marker",
            char=first["next"],
        )

    assert all_of_them["matched"] == 3
    assert [match["char"] for match in all_of_them["matches"]] == [
        body.index("marker"),
        body.index("marker", 7),
        body.index("marker", 19),
    ]
    assert first["matched"] == 3, "the count is of the whole text, not the page"
    assert [match["char"] for match in first["matches"]] == [
        body.index("marker"),
        body.index("marker", 7),
    ]
    assert first["next"] == body.index("marker", 19)
    assert [match["char"] for match in rest["matches"]] == [body.index("marker", 19)]


@pytest.mark.asyncio
async def test_a_long_line_pages_by_character_after_a_match() -> None:
    """The user's case: one 120 KB line, two hits, and `limit=1` pages them.

    The window keeps each match small; the character address is what makes the
    second one reachable at all.
    """
    body = "x" * 60000 + " marker " + "y" * 60000 + " marker " + "z" * 100
    second_at = body.index("marker", 60007)
    await save_dump("call_long_pages", body)

    async with Client(cabinet()) as client:
        first = await payload(
            client, "dump_grep", call="call_long_pages", pattern="marker", limit=1
        )
        second = await payload(
            client,
            "dump_grep",
            call="call_long_pages",
            pattern="marker",
            char=first["next"],
            limit=1,
        )
        both = await payload(
            client, "dump_grep", call="call_long_pages", pattern="marker", limit=2
        )

    assert first["matched"] == 2
    assert [match["char"] for match in first["matches"]] == [body.index("marker")]
    assert first["next"] == second_at
    assert [match["char"] for match in second["matches"]] == [second_at]
    assert "marker" in second["matches"][0]["text"]
    assert [match["char"] for match in both["matches"]] == [
        body.index("marker"),
        second_at,
    ], "`limit` is what bounds the page, not the line's size"
    assert "next" not in both, "both matches fitted, so there is nowhere to read on"


@pytest.mark.asyncio
async def test_a_match_longer_than_the_window_still_pages_on() -> None:
    """**No page may answer with no matches and a `next` that names itself.**

    A match whose text fills the budget was fitted before `next` existed; the
    page then dropped it and pointed back at its own address, so passing
    `next` returned the identical page for ever.
    """
    pattern = "A" * 35000
    body = pattern + "x" * 10 + pattern
    await save_dump("call_oversized", body)

    async with Client(cabinet()) as client:
        first = await payload(
            client, "dump_grep", call="call_oversized", pattern=pattern
        )
        second = await payload(
            client,
            "dump_grep",
            call="call_oversized",
            pattern=pattern,
            char=first["next"],
        )

    assert first["matched"] == 2
    assert first["matches"], "the first match is shown, not dropped"
    assert first["matches"][0]["char"] == 0
    assert first["next"] == len(pattern) + 10
    assert [match["char"] for match in second["matches"]] == [len(pattern) + 10]


@pytest.mark.asyncio
async def test_a_casefold_expansion_is_one_match_at_one_address() -> None:
    """`ß` casefolds to `ss`: two folded hits, one character, one match.

    Counting both made `next` equal the shown match's own address, so paging
    never advanced; the text also has no `s` character to find twice.
    """
    await save_dump("call_casefold_one", "ß")

    async with Client(cabinet()) as client:
        found = await payload(
            client, "dump_grep", call="call_casefold_one", pattern="s", limit=1
        )

    assert found["matched"] == 1
    assert [match["char"] for match in found["matches"]] == [0]
    assert "next" not in found


@pytest.mark.asyncio
async def test_a_long_matched_line_keeps_its_addresses_and_is_marked_cut() -> None:
    """A match's line can be longer than the whole window.

    The two addresses are what let the model read it in character mode, so they
    stay; the text is a window around the match and says so.
    """
    body = "start " + "x" * 60000
    await save_dump("call_long_match", body)

    async with Client(cabinet()) as client:
        found = await payload(
            client, "dump_grep", call="call_long_match", pattern="start"
        )

    match = found["matches"][0]
    assert found["matched"] == 1
    assert match["line"] == 1 and match["char"] == 0
    assert match["cut"] is True
    assert match["text_char"] == 0, "the window starts at the line's own start"
    assert match["text"].startswith("start ")
    assert 0 < len(match["text"]) < len(body)
    assert len(match["text"]) <= len("start ") + cabinet_server.GREP_AFTER_CHARS
    assert text_size(json.dumps(found)) <= load().tool_result_policy.settings.bytes


@pytest.mark.asyncio
async def test_a_mid_line_match_gets_a_window_around_it() -> None:
    """Not the head of the line: the window is where the match is.

    A dump is often one minified record — `tool_list`'s output is a 115 KB
    single line — so a pattern tens of kilobytes in used to come back with the
    head, which is the one part that cannot contain the match.  The window
    carries the match, `text_char` says where it starts, and reading from that
    address gives the same text back.
    """
    body = "x" * 60000 + " marker " + "y" * 60000
    await save_dump("call_mid_match", body)

    async with Client(cabinet()) as client:
        found = await payload(
            client, "dump_grep", call="call_mid_match", pattern="marker"
        )
        match = found["matches"][0]
        window = await payload(
            client,
            "dump_read",
            call="call_mid_match",
            mode="char",
            offset=match["text_char"],
            limit=len(match["text"]),
        )

    assert found["matched"] == 1
    assert match["char"] == body.index("marker")
    assert match["cut"] is True
    assert "marker" in match["text"], "the window carries what was asked for"
    assert 0 < match["text_char"] <= match["char"]
    assert len(
        match["text"]
    ) <= cabinet_server.GREP_BEFORE_CHARS + cabinet_server.GREP_AFTER_CHARS + len(
        "marker"
    )
    assert window["text"] == match["text"], (
        "`text_char` is the address the same window is read back from"
    )
    assert text_size(json.dumps(found)) <= load().tool_result_policy.settings.bytes


@pytest.mark.asyncio
async def test_a_second_match_on_a_long_line_windows_its_own_occurrence() -> None:
    """Two matches on one long line: the second's window must surround the second
    occurrence and read back from its own `text_char`.

    `_fit_match_text` used to window the *first* occurrence while addressing it as
    the current match, so the second hit showed the first's surroundings under the
    second's address — the model read the wrong text at the wrong place.
    """
    body = "x" * 60000 + " marker " + "y" * 60000 + " marker " + "z" * 60000
    await save_dump("call_two_matches", body)
    second_at = body.index("marker", body.index("marker") + 1)

    async with Client(cabinet()) as client:
        found = await payload(
            client, "dump_grep", call="call_two_matches", pattern="marker"
        )
        assert found["matched"] == 2
        second = next(m for m in found["matches"] if m["char"] == second_at)
        window = await payload(
            client,
            "dump_read",
            call="call_two_matches",
            mode="char",
            offset=second["text_char"],
            limit=len(second["text"]),
        )

    assert "marker z" in second["text"], "the window is around the second occurrence"
    assert window["text"] == second["text"], "and reads back from its own address"


@pytest.mark.asyncio
async def test_a_huge_pattern_is_not_quoted_back() -> None:
    """Nothing the caller wrote is echoed, so its length costs nothing."""
    await save_dump("call_pattern", dump_body(100))

    async with Client(cabinet()) as client:
        answer = await ask(
            client, "dump_grep", call="call_pattern", pattern="z" * 100_000
        )

    assert json.loads(answer)["matched"] == 0
    assert text_size(answer) <= load().tool_result_policy.settings.bytes


@pytest.mark.asyncio
async def test_a_dump_that_is_not_there_is_said_rather_than_guessed() -> None:
    async with Client(cabinet()) as client:
        with pytest.raises(ToolError, match="no saved output"):
            await ask(client, "dump_read", call="call_never")
        with pytest.raises(ToolError, match="no saved output"):
            await ask(client, "dump_grep", call="call_never", pattern="anything")


@pytest.mark.asyncio
async def test_a_dump_and_a_file_are_read_and_searched_the_same_way() -> None:
    """**One implementation, two kinds.**  The body's source is the only
    difference: given the same text, a dump reader and a file reader answer the
    same window and the same matches."""
    body = dump_body(500, every=50)
    await save_dump("call_same", body)
    source = data_dir() / "same.txt"
    # Bytes, not `write_text`: the platform's newline translation would make
    # the saved file's text a different text from the dump's body.
    source.write_bytes(body.encode("utf-8"))

    async with Client(cabinet()) as client:
        await ask(client, "file_save", paths=[str(source)])
        dump_read = await payload(client, "dump_read", call="call_same")
        file_read = await payload(client, "file_read", path="documents/same.txt")
        dump_grep = await payload(
            client, "dump_grep", call="call_same", pattern="marker"
        )
        file_grep = await payload(
            client, "file_grep", path="documents/same.txt", pattern="marker"
        )

    file_path = file_read.pop("path")
    dump_path = dump_read.pop("path")
    file_grep.pop("path")
    dump_grep.pop("path")
    assert file_read == dump_read
    assert file_grep == dump_grep
    assert file_path == "agents/jack/cabinet/documents/same.txt"
    assert dump_path == "agents/jack/cabinet/dumps/call_same.md"
    assert (data_dir() / file_path).is_file() and (data_dir() / dump_path).is_file()


@pytest.mark.asyncio
async def test_a_dump_is_addressed_by_its_marker_and_never_searched() -> None:
    """A dump is reached by the marker that names it, not by a search.

    It is the one kind nobody wrote, and a body full of a tool's output matches
    on every word it happens to contain — so ranking it against a person's own
    notes is the dilution the one-corpus rule warns about.  It is not in the
    corpus at all: a search that names no kind cannot see it, and naming its
    kind is refused rather than answered with an empty page.  The marker's call
    id is the address, and `dump_read` is the reader.
    """
    await save_dump("call_word", f"{WORD} is in this output\nand a second line")

    async with Client(cabinet()) as client:
        anywhere = await payload(client, "cabinet_search", keywords=[WORD])
        with pytest.raises(ToolError, match="'note', 'diary', 'file' or 'report'"):
            await ask(client, "cabinet_search", keywords=[WORD], kind=DUMP)
        read = await payload(client, "dump_read", call="call_word")

    assert "call_word" not in keys(anywhere["results"])
    assert "is in this output" in read["text"], "the marker is the address"


@pytest.mark.asyncio
async def test_an_attachment_is_stored_but_not_indexed() -> None:
    """The store holds six kinds and indexes four.

    A dump and an image share the directory, the table and the write path with
    the documents — that is what makes a turn's text and bytes one cabinet —
    but their address is the marker in the turn, so neither the keyword index
    nor the vector index is written for them.  `sync`'s count is the corpus's,
    because that is the set the vector pass is supposed to cover.
    """
    store = store_of(index_path("jack"))
    embedder = StubEmbedder()
    await store.sync(embedder)
    await store.write(
        DUMP, "call", mode=UPSERT, text=f"{WORD} in a tool output", embedder=embedder
    )
    await store.write(
        IMAGE,
        "pictures/x.png",
        mode=UPSERT,
        file_path="pictures/x.png",
        mime="image/png",
        embedder=embedder,
    )
    await store.write(NOTE, "readable", text=f"a note about {WORD}", embedder=embedder)

    attachments = "SELECT id FROM cabinet_doc WHERE kind IN (?, ?)"
    kinds = (DUMP, IMAGE)
    with store._connect() as connection:
        indexed = connection.execute(
            f"SELECT COUNT(*) AS n FROM cabinet_fts WHERE rowid IN ({attachments})",
            kinds,
        ).fetchone()["n"]
        chunks = connection.execute(
            f"SELECT COUNT(*) AS n FROM cabinet_chunk WHERE doc_id IN ({attachments})",
            kinds,
        ).fetchone()["n"]
        embedded = connection.execute(
            f"SELECT COUNT(*) AS n FROM cabinet_embedded WHERE doc_id IN ({attachments})",
            kinds,
        ).fetchone()["n"]

    status = await store.sync(embedder)

    assert int(indexed) == int(chunks) == int(embedded) == 0
    assert status["ready"] is True, status["problems"]
    assert status["documents"] == 1, "the corpus, not the rows in the directory"


def test_every_spelling_of_a_day_is_one_diary_key() -> None:
    """**One day is one document.**  `date.fromisoformat` accepts `20260105`,
    `2026-W02-1` and `2026W021`; keeping the caller's spelling made each a
    separate row that also sorted outside the `YYYY-MM-DD` order, so
    `diary_list` could show 2020 above 2030 and a `since` window could exclude
    the day it named.
    """
    assert cabinet_server._diary_key("20260105") == "2026-01-05"
    assert cabinet_server._diary_key("2026-W02-1") == "2026-01-05"
    assert cabinet_server._diary_key("2026-01-05") == "2026-01-05"


@pytest.mark.asyncio
async def test_a_diary_day_is_read_and_removed_in_any_accepted_spelling() -> None:
    """**The read and the remove use the write's key rule.**

    A day written as `20260105` is stored under `2026-01-05`; reading or removing
    it in another accepted spelling of that same day must find it, not refuse a
    key the store never held.  An invalid date is refused the same way the write
    refuses it.
    """
    async with Client(cabinet()) as client:
        wrote = await payload(client, "diary_write", content="the day", date="20260105")
        assert wrote["key"] == "2026-01-05"
        # Read it back in another accepted spelling of the same day.
        read = await payload(client, "diary_read", date="2026-W02-1")
        assert read["key"] == "2026-01-05"
        assert read["text"] == "the day"
        # Remove it in yet another spelling, then it is gone.
        removed = await payload(client, "diary_remove", date="20260105")
        assert removed["key"] == "2026-01-05"
        assert removed["removed"] is True
        with pytest.raises(ToolError, match="no diary entry"):
            await ask(client, "diary_read", date="2026-01-05")
        # An invalid date is refused, consistent with the write.
        with pytest.raises(ToolError, match="is not a date"):
            await ask(client, "diary_read", date="not-a-date")


@pytest.mark.asyncio
async def test_a_diary_summary_takes_the_day_in_any_accepted_spelling() -> None:
    """**A summary is a reader, and it uses the write's key rule.**

    `diary_write` stores `2026-01-05`; a `cabinet_summarize` naming the same day
    as `2026-W02-1` passed the caller's spelling straight to the row lookup, so
    it refused a document that was there — the one corpus kind whose key has a
    canonical spelling and the one tool that did not use it.
    """
    async with Client(cabinet()) as client:
        await ask(client, "diary_write", content="the day", date="20260105")
        written = await payload(
            client,
            "cabinet_summarize",
            kind=DIARY,
            key="2026-W02-1",
            summary="about the migration",
            tags="work",
        )
        read = await payload(client, "diary_read", date="2026-01-05")
        with pytest.raises(ToolError, match="is not a date"):
            await ask(
                client,
                "cabinet_summarize",
                kind=DIARY,
                key="not-a-date",
                summary="x",
            )

    assert written["key"] == "2026-01-05"
    assert written["summary"] == "about the migration"
    assert read["summary"] == "about the migration", "the summary found the row"
    assert read["tags"] == "work"


@pytest.mark.asyncio
async def test_a_cancelled_copy_finishes_the_take_back_after_the_worker_stops(
    isolated_runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**The worker is still writing when the coroutine's take-back runs.**

    `asyncio.to_thread` cannot stop a thread, and Windows refuses an unlink
    while the copy holds the destination open — so the immediate take-back
    failed and the orphan survived.  The test makes that window explicit: the
    first discard happens while the copy is "held" and is swallowed exactly as
    Windows would swallow it, and the worker's own take-back is what must
    finish the job.
    """
    source = data_dir() / "slow.txt"
    source.write_bytes(b"the bytes\n")
    opened = store_of(index_path("jack"))
    target = opened.root / "documents" / "slow.txt"
    held = threading.Event()
    release = threading.Event()

    def slow_copy(src, dst):
        with open(dst, "wb") as handle:
            handle.write(b"the ")
            held.set()
            release.wait(5)
            handle.write(b"bytes\n")
        held.clear()

    real_discard = cabinet_server.discard_file

    def windows_like(path):
        if held.is_set():
            # An open handle: the real one would log the refusal and move on.
            return
        real_discard(path)

    monkeypatch.setattr(cabinet_server.shutil, "copy2", slow_copy)
    monkeypatch.setattr(cabinet_server, "discard_file", windows_like)
    task = asyncio.create_task(
        cabinet_server._save_entry(
            opened, str(source), title="", tags="", summary="", category=""
        )
    )
    try:
        await asyncio.to_thread(held.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()

    for _ in range(200):
        if not target.exists():
            break
        await asyncio.sleep(0.01)
    assert not target.exists(), "the worker finished the take-back"


# --- text a provider may hand as lone surrogates ------------------------------
#
# A provider's JSON can carry a lone surrogate in a tool argument, and every
# boundary here — SQLite, the filesystem, the embedder, FastMCP's JSON answer —
# refuses UTF-8 it cannot encode.  The repair belongs at the boundary: every
# model string is made storable once, before it is answered, stored or asked,
# so an answer is the same text as the row and no committed write ends in a
# serialisation error.


def _fixed(value: str) -> str:
    return value.replace("\ud800", "\ufffd")


@pytest.mark.asyncio
async def test_a_lone_surrogate_in_a_written_field_is_repaired_in_answer_and_row() -> (
    None
):
    """A write's answer and its row carry the same repaired text.

    A lone surrogate in a title, tag, summary or period reached the stored row
    only through `_store`, while the row the tool answered with still carried
    the raw surrogate — so FastMCP failed to serialise the answer after the
    write committed, and a read answered different text from the write.
    """
    bad = "bad\ud800text"
    fixed = _fixed(bad)

    async with Client(cabinet()) as client:
        note = await payload(
            client, "note_write", subject="surrogate", content="body", tags=bad
        )
        note_read = await payload(client, "note_read", subject="surrogate")
        report = await payload(
            client,
            "report_write",
            title="report",
            content="body",
            tags=bad,
            period_start=bad,
        )
        report_read = await payload(client, "report_read", title="report")
        diary = await payload(
            client, "diary_write", content="body", date="2026-01-01", tags=bad
        )
        summarised = await payload(
            client,
            "cabinet_summarize",
            kind=NOTE,
            key="surrogate",
            summary=bad,
            tags=bad,
        )
        annotated = await payload(client, "note_read", subject="surrogate")

    assert note["tags"] == note_read["tags"] == fixed
    assert report["tags"] == report_read["tags"] == fixed
    assert report["period_start"] == report_read["period_start"] == fixed
    assert diary["tags"] == fixed
    assert summarised["summary"] == annotated["summary"] == fixed
    assert summarised["tags"] == annotated["tags"] == fixed


@pytest.mark.asyncio
async def test_a_lone_surrogate_in_a_key_is_echoed_repaired_by_remove_and_dump() -> (
    None
):
    """Keys come back as the row holds them, never as the raw argument.

    A repaired key is stored under U+FFFD; echoing the caller's surrogate back
    in `note_remove`'s answer or `dump_save`'s `kept` made the answer fail to
    serialise — after the note was already deleted or the dump written.
    """
    bad = "bad\ud800call"
    fixed = _fixed(bad)

    async with Client(cabinet()) as client:
        wrote = await payload(client, "note_write", subject=bad, content="body")
        removed = await payload(client, "note_remove", subject=bad)
        dumped = await payload(client, "dump_save", call=bad, output="out")
        image = await payload(
            client, "image_save", url="data:image/png" + bad + ";base64,AAAA"
        )
        sourced = await payload(client, "image_source", key=image["key"])
        url_image = await payload(
            client, "image_save", url="https://example.test/" + bad
        )

    assert wrote["key"] == fixed
    assert removed == {"kind": NOTE, "key": fixed, "removed": True}
    assert dumped["kept"] == fixed
    assert image["mime"] == _fixed("image/png" + bad)
    assert sourced["key"] == image["key"]
    assert url_image["source"] == "https://example.test/" + fixed


@pytest.mark.asyncio
async def test_image_save_reads_an_uppercase_scheme_as_the_same_url() -> None:
    """The URL grammar is case-insensitive for schemes; the tool reads it so."""
    async with Client(cabinet()) as client:
        url = await payload(client, "image_save", url="HTTPS://example.test/shot.png")
        data = await payload(client, "image_save", url="DATA:image/png;BASE64,AAAA")

    assert url["source"] == "HTTPS://example.test/shot.png"
    assert url["key"].startswith("pictures/url-")
    assert data["mime"] == "image/png"


@pytest.mark.asyncio
async def test_a_lone_surrogate_in_a_file_save_field_is_repaired() -> None:
    """Saved-file fields, categories and failed sources are all made storable.

    A category with a lone surrogate crashed the SQLite binding in
    `file_list`; a failed source's raw entry or error text broke the answer's
    serialisation; and the saved row's title, tags and summary came back raw.
    """
    bad = "bad\ud800text"
    fixed = _fixed(bad)
    source = data_dir() / "fixable.txt"
    source.write_bytes(b"x")

    async with Client(cabinet()) as client:
        saved = await payload(
            client,
            "file_save",
            paths=[str(source)],
            title=bad,
            tags=bad,
            summary=bad,
            category="docs" + bad,
        )
        listed = await payload(client, "file_list", category="docs" + bad)
        missing = await payload(client, "file_save", paths=[bad])

    row = saved["saved"][0]
    assert row["key"] == f"docs{fixed}/fixable.txt"
    assert (row["title"], row["tags"], row["summary"]) == (fixed, fixed, fixed)
    assert keys(listed["entries"]) == [row["key"]]
    assert missing["saved"] == []
    assert missing["failed"][0]["source"] == fixed
    assert "\ud800" not in missing["failed"][0]["error"]


class Utf8Embedder(StubEmbedder):
    """An embedder whose hop, like the real one, refuses unrepaired surrogates."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        for text in texts:
            text.encode("utf-8")
        return await super().embed(texts)


@pytest.mark.asyncio
async def test_a_lone_surrogate_in_a_search_input_is_repaired_before_the_embedder() -> (
    None
):
    """A sentence and a keywords-only query reach the UTF-8 embedder repaired.

    The keyword expression already applied `storable`; the meaning leg did not,
    so the same provider argument failed with `UnicodeEncodeError` out of the
    embedding request.
    """
    embedder = Utf8Embedder()

    async with Client(build_server(load(), embedder=embedder)) as client:
        await payload(
            client, "note_write", subject="one", content=f"a note about {WORD}"
        )
        by_sentence = await payload(
            client, "cabinet_search", sentences=["bad\ud800term"]
        )
        by_words = await payload(client, "cabinet_search", keywords=["bad\ud800word"])

    asked = [text for call in embedder.calls for text in call]
    assert "bad\ufffdterm" in asked
    assert "bad\ufffdword" in asked
    assert by_sentence["browsed"] is False
    assert by_words["browsed"] is False


@pytest.mark.asyncio
async def test_a_bound_the_grammar_does_not_know_is_the_tools_refusal() -> None:
    """A listing's bad time bound is a `ToolError`, not FastMCP's wrapper.

    `InvalidTimeBound` escaped `off_loop` on the listing tools and reached the
    model behind `Error calling tool '<name>': …` with a traceback in the log,
    while `cabinet_search` answered its own sentence.
    """
    async with Client(cabinet()) as client:
        for tool, arguments in (
            ("note_list", {"since": "whenever"}),
            ("diary_list", {"until": "whenever"}),
            ("file_list", {"since": "whenever"}),
            ("report_list", {"until": "whenever"}),
            ("cabinet_search", {"since": "whenever"}),
        ):
            with pytest.raises(ToolError) as caught:
                await ask(client, tool, **arguments)
            said = str(caught.value)
            assert said.startswith(("invalid since bound", "invalid until bound")), said
            assert "Error calling tool" not in said


@pytest.mark.asyncio
async def test_a_keyword_search_without_a_vector_index_never_asks_the_embedder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cabinet with no meaning leg answers its words without an embedder.

    The keyword expression is already enough when no vector table exists; a
    sentences-only search still raises, and a keyword-only search answers with
    `meaning: not_indexed`.  A browse on a server whose cabinet is already
    synced does not resolve the embedder either.
    """
    store = store_of(index_path("jack"))
    embedder = StubEmbedder()
    await store.sync(embedder)
    await store.write(NOTE, "one", text="some text", embedder=embedder)
    with store._connect() as connection:
        connection.execute("DROP TABLE cabinet_vec")
        connection.execute("DELETE FROM index_meta WHERE key = 'vector_identity'")

    class NoEmbedder(StubEmbedder):
        async def embed(self, texts: list[str]) -> list[list[float]]:
            raise AssertionError(
                "the embedder was asked for a meaning leg that is gone"
            )

    answer = await store.search(keywords=["some"], embedder=NoEmbedder())
    assert [row["key"] for row in answer["results"]] == ["one"]
    assert answer["meaning"] == "not_indexed"

    async def unreachable(connection: object) -> Any:
        raise AssertionError("browse asked for an embedder")

    server = build_server(load(), embedder=StubEmbedder())
    async with Client(server) as client:
        await ask(client, "note_write", agent="jill", subject="fresh", content="body")
        monkeypatch.setattr(
            "slife2.clients.embedder.EmbedderConnection.get", unreachable
        )
        browsed = await payload(client, "cabinet_search", agent="jill")

    assert keys(browsed["results"]) == ["fresh"]
    assert browsed["browsed"] is True


@pytest.mark.asyncio
async def test_a_char_window_returns_the_whole_remainder_when_it_fits() -> None:
    """A window that holds the rest of the text omits `next`, so it must win.

    Only the full remainder can omit the `next` field; when it fits by a few
    bytes, every shorter count carries `next` and does not — the binary search
    read that non-monotonic size as "shorter fits", stopped early and answered
    a spurious partial window with a `next` for text that fit whole.
    """
    body = "x" * 1970  # exactly fills the 2048-byte window with this path
    await save_dump("call_exact", body)
    tight = with_tool_result(load(), bytes=2_048)

    async with Client(build_server(tight, embedder=StubEmbedder())) as client:
        answer = await ask(client, "dump_read", call="call_exact", mode="char")

    assert text_size(answer) <= 2_048
    page = json.loads(answer)
    assert page["text"] == body
    assert page["chars"] == len(body)
    assert "next" not in page


@pytest.mark.asyncio
async def test_a_dot_category_lists_no_file_rather_than_every_file() -> None:
    """`.` and `..` are stripped to nothing by the folder normalisation.

    Read as an empty category they meant "no filter", so `file_list(category=".")`
    answered with every saved file instead of the folder nobody has — and the
    save side already refuses a category that is not one folder name.
    """
    source = data_dir() / "dotted.txt"
    source.write_bytes(b"x")

    async with Client(cabinet()) as client:
        await ask(client, "file_save", paths=[str(source)])
        everything = await payload(client, "file_list")
        dotted = await payload(client, "file_list", category=".")
        parent = await payload(client, "file_list", category="..")
        spaced = await payload(client, "file_list", category=" . ")

    assert everything["total"] == 1
    assert dotted["total"] == parent["total"] == spaced["total"] == 0
