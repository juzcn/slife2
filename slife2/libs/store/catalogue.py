"""The tool catalogue — `tools.db`.

One row per tool the model may be given, with two indexes over the rows: a
keyword one (`tool_fts`) and a semantic one (`tool_vec`).  **The machinery those
two are made of is `slife2.libs.store.index`'s** — the connection and its pragmas, the DDL,
the recorded identity that decides a rebuild, the chunk write, the paging and
the fusion — so a catalogue of its own costs a table and a set of documents
rather than a second implementation of all six.

**One file for the whole data directory, not one per agent.**  `--agent`
partitions the turns and nothing else: one hub serves every conversation and
cannot tell them apart, so which tools are installed — and which of them the
model has loaded — is a property of the machine.

**The hub opens this file, and holds nothing else of it.**  The catalogue used
to be served over MCP by a plugin of its own; it is an in-process `ToolStore`
now (`slife2.plugins.toolhub.server.Catalogue`), because a store has one writer and one writer
is what a SQLite lock already is (SDD §2.4).  The split that survives is
the one that matters: which tools exist is the hub's decision, what is known
about them is this file's record.

**It was `slife2.libs.store.db`'s until the two halves stopped sharing anything but a
logger.**  What is left in common is the record of what the model has *loaded*,
and that is a column here rather than a fact about a conversation.  A module
holding both makes every question about one of them a question about a file that
is mostly about the other — the turns are a history nothing can reconstruct,
and this is a set of rows the servers can be asked again.
"""

from __future__ import annotations

import contextlib
import json
import logging
import re
import sqlite3
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import sqlite_vec

from slife2.helpers.clock import now
from slife2.helpers.threads import off_loop
from slife2.libs.paging import page_window
from slife2.libs.store import textindex
from slife2.libs.store.index import (
    _OVERFETCH,
    SYNC_BATCH,
    Embedder,
    _marks,
    _rowid,
    _table_ddl,
    as_similarity,
    begin_rebuild,
    checked_vectors,
    chunks,
    clear_vectors,
    connect_to,
    connection_to,
    embed_rows,
    filter_clause,
    fuse_shortlist,
    index_meta,
    meanings_by_cosine,
    page_limit,
    place_vectors,
    rebuild_vector_index,
    rows_in_order,
    set_index_meta,
    storable,
    table_exists,
    vector_identity,
    vector_table_gone,
)

logger = logging.getLogger(__name__)

#: The categories whose owner is a *server* — and therefore the only rows with a
#: load state and a connectivity verdict.  This set is the whole of what "is
#: this a function tool?" means, so there is no second column to keep in sync
#: with it: a derived `type` column would be exactly that second column.
#:
#: `plugin` is ours, and it is the only one of the three that is: a plugin is a
#: server slife2 starts and therefore one that carries the plugin contract
#: (`slife2.libs.plugin.protocol`), while `mcp` and `rest` are somebody else's process,
#: reached as a client.  The word is chosen for what it keeps apart in a
#: sentence — a plugin *is* an MCP server, so calling ours "MCP servers" would
#: distinguish them from the twenty under `mcp:` not at all — and the
#: difference it names is load-bearing: `required` on the hub's connection, a
#: missing one failing the turn, and tools that start loaded (SDD §7.1).
PLUGIN = "plugin"

#: A **job**: a tool the model wrote for itself, as a Python function in the
#: data directory's `jobs/` folder.  It is a *function* category rather than a
#: document one — the row is callable and has a load state — and it is the only
#: category whose implementation is a file the model authored rather than a
#: server somebody configured.
JOB = "job"

FUNCTION_CATEGORIES = frozenset({PLUGIN, "mcp", "rest", JOB})

#: The two categories **nothing is connected to**, and the two the model cannot
#: load.  A skill is a document, read by `slife2-skills`; a `cli:` entry is a
#: program already on this machine, declared by `slife2-cli`.  Neither has a
#: connection that could be down and neither has a load state to have — and both
#: are rows all the same, because that is how `tool_search` reaches them: a
#: playbook nobody catalogued is a playbook found only by a model that already
#: knew its name (`skill_use` reads one; a row is what makes it findable).
SKILL = "skill"
CLI = "cli"

#: Everything the code can write, which is what the live table's `CHECK` must
#: accept.  A `job` is the model's own code made into a tool, so it is a
#: function category: it is callable and loadable, unlike a skill or a command.
#: The DDL is checked at open and a file that is not this build's is rebuilt
#: rather than migrated — which is what adding `cli` did, and what adding `job`
#: does again.
CATEGORIES = FUNCTION_CATEGORIES | {SKILL, CLI}

#: `tool.status` — the row's whole closed domain, and three MUTUALLY EXCLUSIVE
#: values: a row is in exactly one of them, so an `error` row is never also an
#: enabled one.  `disabled` is the *config's* answer (the `enabled: false`
#: switch), `error` is the *runtime's* verdict (whose owner is unusable right
#: now), and `enabled` is everything else.  Off is not down: a server switched
#: off while it was failing is `disabled`, and the two are different things to
#: do something about.
STATUS_ENABLED = "enabled"
STATUS_DISABLED = "disabled"
STATUS_ERROR = "error"

#: The column's whole domain as a set, for the two places that ask membership
#: rather than compare: the DDL check read at open, and a merged row that
#: carries its own verdict (`_plan`).
STATUSES = frozenset({STATUS_ENABLED, STATUS_DISABLED, STATUS_ERROR})

#: `tool.load_status` — what the *model* decided, and the one thing in this file
#: that is not derived from anything: every other column can be rebuilt by
#: asking the servers again, and this one cannot.  `'n/a'` for a skill, which
#: has no load concept.
LOADED = "loaded"
UNLOADED = "unloaded"

#: The third `load_status`, and **a state rather than an absence**: a skill and
#: an installed command have no load concept at all, so neither `loaded` nor
#: `unloaded` is true of them.  It is spelled out because the model reads it in
#: a `tool_search` result; the free-text columns do not use it — their absence
#: is the empty string, which every reader already treats as "nothing here".
NOT_APPLICABLE = "n/a"

#: The `_`-prefixed names that are still injected: the harness tools, which are
#: in the model's list *because* their pairs are written into its history.  A
#: name in this set is injected, callable, and evictable only in the sense that
#: nothing of ours ever is — see `_injectable_sql` for the argument, and
#: `slife2.plugins.agent.core.CHECK_NEW_INPUT` for the mid-turn delivery.
#:
#: **This set is the intersection of two different questions**, which is why it
#: is spelled out rather than derived: `slife2.libs.turn.tools` has the vocabulary, and its
#: point is that the `_` mark answers *who calls it* — the model's list and the
#: unload rule are asked separately.  Here the two answers happen to line up,
#: because what makes a tool a harness tool is a pair, and a pair has to name a
#: tool the request declares.  All three are here for that one reason.
#:
#: Spelled rather than imported for the reason `PLUGIN` is spelled in two
#: modules: the hub must not be importable from the catalogue's half, and the db
#: must not import a server.
#: The fixed part of the model-visible harness tools.  The selected
#: `messages.live_context` policy adds its own (`MessagesPolicy.model_visible_tools()`),
#: passed in by the hub as `visible` — the two harness pairs it writes are
#: names that policy owns, so a different kind brings different names.
MODEL_VISIBLE_HARNESS_TOOLS = frozenset({"_check_new_input"})

#: The columns the code reads or writes on `tool`, checked at open in both
#: directions: a missing column cannot answer a query, and an unknown one is a
#: column this build does not write.
_TOOL_COLUMNS = frozenset(
    {
        "name",
        "description",
        "category",
        "source_id",
        "remote_name",
        "schema",
        "status",
        "load_status",
        "last_loaded",
        "last_used",
    }
)

#: The `tool` columns whose DDL is a closed domain, and the values this build
#: writes into each.  Parsed rather than substring-matched: `'skill'` is an
#: ordinary word another clause could carry.  Read at open, because a file whose
#: DDL accepts fewer values passes the column check and then raises
#: `IntegrityError` at the first write — inside a tool call, where the hub reads
#: it as the catalogue refusing one caller's data.
_CHECKED_DOMAINS: dict[str, frozenset[str] | set[str]] = {
    "category": CATEGORIES,
    "status": STATUSES,
    "load_status": {LOADED, UNLOADED, NOT_APPLICABLE},
}


def _check_values(ddl: str, column: str) -> set[str] | None:
    """The values a live `tool` DDL accepts for one CHECKed column, or `None`.

    Scoped to that column's own clause rather than the whole statement on
    purpose: `'skill'` and `'rest'` are ordinary words another clause could
    carry, and a substring test would call a list complete when it was not.
    """
    found = re.search(
        rf"check\s*\(\s*{re.escape(column)}\s+in\s*\(([^)]*)\)",
        ddl,
        re.IGNORECASE,
    )
    if found is None:
        return None
    return {
        value.strip().strip("'\"")
        for value in found.group(1).split(",")
        if value.strip()
    }


#: The version of what a tool row is *found* by and *about* is
#: `slife2.libs.store.textindex.RULES_VERSION` — the same one the turns use, because it is
#: the same `normalize`/`terms` that produce both.  That is the shared contract;
#: what the catalogue adds to it is `TOOL_FTS_VERSION` below (which fields this
#: index holds), and the keyword index is stamped with the two together.
#:
#: The `bm25` column weights, in `tool_fts`'s column order.  A tool is found by
#: its name far more often than by anything else about it — "the calculator" and
#: `calc` have to meet — so the name dominates and the schema, which is
#: long and full of punctuation, counts for least.
BM25_WEIGHTS = (5.0, 2.0, 1.0, 1.0, 0.5)

#: The columns the keyword index holds, in `BM25_WEIGHTS`'s order.
_FTS_FIELDS = ("name", "description", "category", "source_id", "schema")

#: The version of the keyword index's own **field list and weights**, beside the
#: shared text rules in `slife2.libs.store.textindex.RULES_VERSION`.  A change
#: here — a column added, a weight moved — makes the stored index the wrong
#: index for its rows, and `_sync_text_index` rebuilds it when the stamp differs.
#: Separate from `RULES_VERSION` because the turn and cabinet indexes share that
#: one, and a catalogue column is not a reason to rebuild either of them.
TOOL_FTS_VERSION = "3"

#: The keyword table's DDL, in one place because two writers use it: the schema
#: at open, and `_sync_text_index` when the field list has moved.  A version
#: change means the table has a column the live one does not, and only a DROP
#: and CREATE can give it one — `DELETE` is for a rules change, not a shape one.
_FTS_SCHEMA = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS tool_fts USING fts5("
    f"{', '.join(_FTS_FIELDS)}, {textindex.FTS_TOKENIZE})"
)

#: How many rows one page may hold — a search's, and the listing's.  A cap
#: rather than a preference: `limit` arrives from a model, and a model that asks
#: for the whole catalogue should get a page and be told how many there are.
MAX_TOOL_PAGE = 200

#: What a listing hands over when the caller names no size.  **Not the cap.**
#: A search answers ten because it is looking for *a* tool; a browse is read as
#: a page of names, and a hundred and twenty of them is a context spent on a
#: list nobody asked to read at once.  The row count the catalogue holds is in
#: `total`, so a page this size says how much is behind it.
DEFAULT_TOOL_PAGE = 20

#: The category list the DDL's `CHECK` is built from, so the two cannot drift:
#: the constant is the one statement of which categories exist, and the live
#: table is compared against it at open.
_CATEGORY_CHECK = ",".join(f"'{name}'" for name in sorted(CATEGORIES))

_TOOL_SCHEMA = f"""
-- One row is one tool, and `category` is the whole of what it is: there is no
-- derived `type` column, because every question one would answer ("does this
-- row have a load state?") is a membership test over FUNCTION_CATEGORIES.
--
-- Every column carries a default and none is nullable: an empty string is "no
-- text", and `'n/a'` is the load state of a tool that has none, so no reader
-- needs an IS NULL arm.
--
-- Two stamps, and they answer two different questions.  `last_loaded` is when
-- the row entered the model's list — the operator's `tool_schema.tool_load.autoload`, or the
-- model's own `func_tool_load`.  `last_used` is when the model last *called* it,
-- written by the hub after every routed call.  The budget evicts by whichever of
-- the two is newer (`MAX`), so a tool that is being called outlives one that was
-- merely loaded later, and a tool loaded a moment ago and not yet used is not
-- the first thing to go.  `''` means "never", and sorts below every timestamp.
CREATE TABLE IF NOT EXISTS tool (
    name        TEXT PRIMARY KEY NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    category    TEXT NOT NULL CHECK (category IN ({_CATEGORY_CHECK})),
    source_id   TEXT NOT NULL DEFAULT '',
    remote_name TEXT NOT NULL DEFAULT '',
    schema      TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'enabled'
                CHECK (status IN ('enabled','disabled','error')),
    load_status TEXT NOT NULL DEFAULT 'unloaded'
                CHECK (load_status IN ('loaded','unloaded','n/a')),
    last_loaded TEXT NOT NULL DEFAULT '',
    last_used   TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_tool_status ON tool(status);
CREATE INDEX IF NOT EXISTS idx_tool_source ON tool(source_id);
CREATE INDEX IF NOT EXISTS idx_tool_category ON tool(category);
CREATE INDEX IF NOT EXISTS idx_tool_load ON tool(load_status);

-- The keyword leg.  Not `content='tool'`: the text an FTS5 table has to hold is
-- *normalized* — a space between every pair of CJK characters, because that is
-- what makes each of them a token (`slife2.libs.store.textindex`) — and normalization is
-- not a column value, so there is nothing for an external-content index to
-- point at.  The row is written by this module, in the same transaction as the
-- row it indexes.
{_FTS_SCHEMA};

-- Which tool a vector belongs to.  A row in `tool_vec` is a *chunk*, not a tool
-- — `vec0` holds one vector per row, and a long schema embedded whole would
-- describe all of it a little and none of it well — so this is what turns a hit
-- back into a name, and what a rebuild deletes by.
CREATE TABLE IF NOT EXISTS tool_chunk (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    chunk_index INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tool_chunk_name ON tool_chunk(name);

-- What the two indexes were built with, so that a changed embedding model, width
-- or normalization rule is a rebuild rather than a migration.
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

#: What `PRAGMA application_id` makes a file say about itself: that it is a tool
#: catalogue this build wrote.  The marker lives in the file because the path's
#: `(st_dev, st_ino)` does not survive a deletion — POSIX filesystems reuse a
#: freed inode, so the pair would call an empty replacement "the same file" and
#: every statement would fail `no such table: tool`.  The magic is `SLF2`.
_APPLICATION_ID = 0x534C4632

#: The columns a search result carries, in the order it carries them.  `schema`
#: is reported as a *size* rather than as text: it is the tool's whole parameter
#: JSON, a model reading a result has no use for it, and what it does tell a
#: reader is whether the tool declares anything at all.
_SEARCH_COLUMNS = (
    "name",
    "description",
    "category",
    "source_id",
    "status",
    "load_status",
)


def _in_list(values: Any) -> str:
    """A SQL `IN` list of quoted literals, from a set of constants."""
    return ",".join(f"'{value}'" for value in sorted(values))


#: The version of the text a tool's vector is made of — **the catalogue's own
#: text contract, beside `textindex.RULES_VERSION`'s shared one.**
#:
#: `RULES_VERSION` covers what `normalize` and `terms` produce, and every corpus
#: uses it; this covers *which columns* `tool_document` reads, which is a fact
#: about this catalogue and about nothing else.  It is folded into the vector
#: identity where the index is built, because a stored vector is a function of
#: the text it was made from: adding a column makes every existing vector the
#: wrong vector for its row, exactly as changing the model does, and the rebuild
#: is the same one.  **Bump it with any change to `tool_document`** — including
#: the order of what it joins, because the text is what the vector is of.
TOOL_DOCUMENT_VERSION = "3"


def _vector_identity(embedder: Embedder) -> str:
    """What this catalogue's vector index was built with.

    `vector_identity` is the model and the shared text rules; the suffix is the
    catalogue's own document contract, which the other two corpora do not have.
    Keeping it here rather than in `slife2.libs.store.index` is what makes a
    change to `tool_document` rebuild this index and leave the turn and cabinet
    indexes alone.
    """
    return f"{vector_identity(embedder)}|tool-document/{TOOL_DOCUMENT_VERSION}"


def tool_document(row: Mapping[str, Any]) -> str:
    """The text a tool is *about*, which is what its vector is a vector of.

    Name, description and the parameter schema, and nothing else: those are the
    three things a model chooses a tool by, and the rest of the row is
    bookkeeping (`source_id`, `status`) that describes the record rather than the
    tool.  Through `storable` for the reason the turn's text is: this string goes
    out as JSON on its way to an embedding model, and a lone surrogate cannot be
    encoded.

    A change to this function is a change to the vector identity
    (`TOOL_DOCUMENT_VERSION`).

    **Every row has one, so every row has a vector.**  The *schema* is worth
    embedding because it holds only the parameters — the whole tool definition
    is not here — and a tool with none is exactly the kind a model looks for by
    what it does: "open a page and take a screenshot" is a description, not an
    argument list.  A name is never empty, so the document never is either.
    """
    parts = [str(row.get("name") or ""), str(row.get("description") or "").strip()]
    schema = str(row.get("schema") or "")
    if schema.strip():
        parts.append(schema)
    return storable("\n\n".join(part for part in parts if part))


def _tool_dict(row: sqlite3.Row) -> dict[str, Any]:
    """One stored row, as the callers of this module read it."""
    return {
        "name": str(row["name"]),
        "description": str(row["description"]),
        "category": str(row["category"]),
        "source_id": str(row["source_id"]),
        "remote_name": str(row["remote_name"]),
        "schema": str(row["schema"]),
        "status": str(row["status"]),
        "load_status": str(row["load_status"]),
    }


def _name_taken(name: str, owner: str) -> ValueError:
    """The refusal for a tool name another source already owns.

    **One sentence, because the two places that can discover the collision are
    the same fact.**  `_plan` sees it when one merge lists a name a stored row
    owns; `_apply` sees it as the insert's primary key when another merge
    claimed the name between the plan and the write.  Both are a naming
    refusal — this source's list cannot be recorded — and neither is the
    catalogue being broken, so both raise this rather than letting
    `sqlite3.IntegrityError` be read as a catalogue failure.
    """
    return ValueError(
        f"{name!r} is already {owner}'s tool; a name is a row's identity, so two "
        f"sources cannot offer one (rename the server or the tool)"
    )


def _names_collide(name: str, source: str, first: str, second: str) -> ValueError:
    """The refusal for one source offering two tools under one model name.

    A provider accepts only letters, digits, underscore and hyphen, so a
    server's `read.file` and its `read_file` both become `read_file`
    (`slife2.clients.gateway.sanitise`) — two tools, one name the model can
    call.  Keeping either and warning would make the one advertised name run
    the other tool, which is the failure `sanitise` says the catalogue refuses.
    The two remote names are in the sentence because they are the correction.
    """
    return ValueError(
        f"{source} offers two tools whose names both become {name!r} "
        f"({first!r} and {second!r}); a name is a row's identity and a "
        f"provider-legal spelling has to be unique — rename one of the tools"
    )


def unknown_category(category: str) -> str:
    """The refusal for a category that is not one the table knows.

    **One sentence, because the two places that can discover it are the same
    fact.**  `_plan` sees a merge naming a category the table cannot hold;
    `tool_list` sees a browse filtering by one.  The known words are in the
    refusal because they are the correction; the browse adds its own clause
    about listing all of them, and each caller raises its own kind.
    """
    return f"{category!r} is not a tool category; known: " + ", ".join(
        sorted(CATEGORIES)
    )


def _search_dict(
    row: sqlite3.Row,
    similarity: float | None = None,
    *,
    matched_in: str | None = None,
) -> dict[str, Any]:
    """One search result: what a chooser needs, and no more.

    `similarity` is how close the row is **by meaning**, and every row on a page
    has one — `search` fills it in for the rows the meaning leg never returned,
    which used to be the rows with no number at all.  A caller that has none
    still gets no key rather than an invented `0.0`, which would read as "found
    by meaning, and it is a bad match".

    `matched_in` is the other half and is not a score: the row's own text holds
    every word the caller gave, which is certain where a similarity is graded —
    and is the one piece of evidence a cutoff cannot express, since a row can be
    named exactly whatever it scores (`pandoc`, at 0.514).  **`"line"` or
    `"rest"` says where those words are**: the line the answer prints, or the
    rest of what it is indexed by (its parameters, or a skill's whole playbook).
    That is not a detail: a mark whose evidence is not on the page is a mark the
    reader cannot check.
    """
    found: dict[str, Any] = {column: str(row[column]) for column in _SEARCH_COLUMNS}
    schema = str(row["schema"] or "")
    # `n/a` is the spelling this column carried before absence became the empty
    # string.  A search can still reach a row whose source has not answered
    # since, so it still reads as "no schema"; the model's list cannot see one,
    # because a row there was merged by this build and its schema is `''`.
    found["schema_bytes"] = 0 if schema in ("", "n/a") else len(schema)
    if similarity is not None:
        found["similarity"] = similarity
    if matched_in is not None:
        found["matched_in"] = matched_in
    return found


def _listing_dict(row: sqlite3.Row) -> dict[str, Any]:
    """One row of a listing: the same columns a search result is chosen by.

    **No score and no evidence marker**, because a listing ranks nothing: the
    order is the page's (`category, source_id, name`), so a number here would be
    a number that did not order what the reader sees — the one property a search
    result keeps and this answer must not pretend to. `schema_bytes` is left out
    for the neighbouring reason: it is a search's hint about whether a row
    declares anything, and a listing is not choosing between rows.

    The values are the stored ones, in the column names `_SEARCH_COLUMNS` gives,
    because the wording a model reads is the hub's (`slife2.plugins.toolhub.server`) and
    this layer answers facts.
    """
    return {column: str(row[column]) for column in _SEARCH_COLUMNS}


def tool_row(
    *, name: str, description: str, remote_name: str, schema: Any
) -> dict[str, Any]:
    """One tool as the catalogue's row — the one spelling of the merge contract.

    **Two callers build this row**: the hub for its own plugins' tools, and a
    family plugin for the tools of a server somebody else runs.  They had copies
    that already disagreed (`ensure_ascii`, the field the schema came off, `if
    schema` against `if parameters`), and a new column would have to be added to
    both.  A name is opaque here; `remote_name` is what the far end calls it and
    the schema is the model's JSON Schema as text — empty when there is none.
    """
    return {
        "name": name,
        "description": description,
        "remote_name": remote_name,
        "schema": json.dumps(schema, ensure_ascii=False) if schema else "",
    }


class ToolStore:
    """The tool catalogue: what the model may call, and what it has loaded.

    The hub writes and reads it in-process, and this is the half that remembers
    — see the section banner above for why the two are separate.

    **Nothing here is per-conversation.**  One file, and one loaded set in it:
    the hub serves every conversation and cannot tell them apart, so what is
    installed and what has been loaded belongs to the data directory.

    **A merge embeds before it writes.**  The vector needs a call to a model,
    which belongs on the event loop and not inside a transaction — so the call
    happens first and the row, its keyword text and its vector are written
    together.  That is what makes a merge that cannot embed write nothing;
    `sync_indexes` is for vectors a crash lost, not for rows this path left
    behind.
    """

    def __init__(
        self,
        path: Path,
        *,
        threshold: int,
        autoload: Iterable[str] = (),
        known: Iterable[str] | None = None,
    ) -> None:
        #: The most function tools the model may hold — see
        #: `slife2.libs.turn.policy.ToolLoadSettings`.  Held here rather than passed per
        #: call because the count it bounds is a `SELECT COUNT(*)` over these
        #: rows: the budget and the rows it applies to live in one place.
        self.threshold = max(1, int(threshold))
        #: The names that start in the model's list and that neither the budget
        #: nor the model may take back (`tool_schema.tool_load.autoload`).  **A set of tool
        #: names**, not of sources: the unit of the decision is what the model
        #: calls, and one server may offer ninety tools of which two are wanted
        #: every turn.  It is the same set `_seed` loads, `evict` protects and
        #: the hub refuses to unload, so "starts loaded", "cannot be evicted" and
        #: "cannot be unloaded" have one spelling.  Taking a name off the list
        #: unloads nothing: it only stops that protection.
        #:
        #: Passed at construction because the config it comes from is read once,
        #: per home, where the store is opened (`slife2.plugins.toolhub.server.open_catalogue`) —
        #: the same place `threshold` is read.
        self.autoload: frozenset[str] = frozenset(str(name) for name in autoload)
        #: Every source name the *config* carries, which is what the boot pass
        #: needs to tell a stale row from a slow one: see `reset`.  It is not the
        #: peers alone — a `mcp:` entry, a `rest-api:` one and the two document
        #: sources are named in the config too, and a boot pass told only about
        #: the plugins reads every one of them as a source that has gone.  The
        #: caller assembles the set (`slife2.plugins.toolhub.server.configured_sources`), because
        #: which sections name sources is knowledge about the config and this
        #: module has none — and it is *names*, not a list of connections: this
        #: file is still told nothing about liveness (`evict`'s `sources` is
        #: where that arrives).
        #:
        #: **`None` is not the empty set, and the difference is destructive.**
        #: `None` is a caller that has not said which sources the config carries,
        #: which is a different fact from a set that happens to be empty — and
        #: the boot pass below is the thing that can tell them apart.  It was a
        #: default of `()`, so omitting the argument *was* the destructive case:
        #: every `plugin`/`mcp`/`rest` row in this file was deleted as the store
        #: opened, with its vectors and its keyword rows, and `tool_search` then
        #: answered about a catalogue nothing had gone wrong with.
        self.known: frozenset[str] | None = (
            None if known is None else frozenset(str(name) for name in known)
        )
        # The **set** is what the boot pass filters with, so an empty one means
        # "the config names no sources" — that is the case `reset` exists for,
        # and it is reachable only from a caller that has read the config
        # (`slife2.plugins.toolhub.server.configured_sources`).  A caller that has not read it
        # passes nothing, and nothing is what the pass then does.
        self.path = path
        #: The file this store last ensured, as `(device, inode)`, and the lock
        #: that serializes a rebuild of it.  A store outlives its file when a
        #: person deletes one, so every connection checks that the path still
        #: holds the file it opened — and that the file still carries this
        #: build's marker, because the pair alone can point at the replacement;
        #: see `_ensure_file`.
        self._identity: tuple[int, int] | None = None
        self._schema_lock = threading.Lock()
        #: **This process's writers queue here.**  One file has one writing
        #: *process* by design — the hub — but not one writing coroutine: a
        #: start-up lists every source at once, so a dozen merges reach the
        #: file together.  See `_connect`'s `write=`.
        self._write_lock = threading.Lock()
        self._ensure_schema()
        # Built means a process has just started, and a verdict this file
        # carries from an older run may be one nothing can justify any more —
        # `reset` is what withdraws the ones the config can speak to, and it
        # runs **only for a caller that named the config's sources**: a store
        # nobody told cannot tell a stale row from one whose section it was
        # never given, and every answer it could give is a deletion.
        if self.known is not None:
            self.reset()
            self.seed_autoload()

    @contextlib.contextmanager
    def _connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        """One connection for this call — `connection_to`'s lifetime, the same
        rule the turn store and the cabinet keep.

        **`write=True` queues this process's writers.**  The file has one
        writing *process* by design — the hub — but not one writing *coroutine*:
        a start-up asks every source for its list at once, so a dozen merges
        reach the file together.  SQLite arbitrated that with
        `storage.sqlite_busy`, a wall-clock promise a loaded machine can break —
        a Windows runner starved two of sixteen writers past it, and `database
        is locked` was read as a catalogue that was not working, which fails the
        whole list.  A lock makes our own writers queue instead of racing the
        timeout; the timeout stays for what it was written for, the file's
        *other* processes.
        """
        lock = self._write_lock if write else contextlib.nullcontext()
        with lock, connection_to(self.path) as connection:
            self._ensure_file(connection)
            yield connection

    # --- the file -------------------------------------------------------------

    def _ensure_file(self, connection: sqlite3.Connection) -> None:
        """Rebuild the schema when this connection is not to the file we built.

        **A catalogue deleted under a running store is a new, empty file, not a
        missing one**: the next connection creates the path, and this store —
        the hub keeps one per home for as long as it lives and ensures the
        schema only at construction — then fails every statement with `no such
        table: tool`.  A person deleting one home's file (the remedy a stale
        schema invites) would have to restart the machine's daemons, including
        the hub every other home is served by.

        **The file has to say which file it is, because the path cannot.**  The
        test used to be the file identity — `(st_dev, st_ino)` — and that pair
        is reused: a file created in a directory that has just lost one is
        handed the freed inode straight back, so the empty replacement presents
        the identity this store recorded for the catalogue it replaced, the
        rebuild is skipped, and every statement fails on the table that was
        never created (ubuntu CI; this machine's filesystem did not reuse it,
        which is why the test above passes here).  The marker `_ensure_schema`
        writes into the file is what decides.

        The stat is still the first look, and it catches the one thing the
        marker cannot: a *different* catalogue copied over the path.  Its marker
        says it is ours, but it is not the file this store opened.  **And the
        shape of its `tool` table catches the copy the stat cannot**: `cp` onto
        the live path keeps the inode and the copy keeps the marker, so a stale
        schema presents both while rejecting rows this build writes — and the
        tool list fails one row at a time instead of the file being rebuilt
        (`_holds_our_file`, `_tool_table`).
        """
        if self._holds_our_file(connection):
            return
        with self._schema_lock:
            if self._holds_our_file(connection):
                return
            self._apply_schema(connection)
            self._identity = self._file_identity()

    def _holds_our_file(self, connection: sqlite3.Connection) -> bool:
        """Whether this connection is to the file this store opened and built.

        **Three answers, because each alone can be copied.**  The identity pair
        catches a *different* file at the path; the marker catches a replacement
        the filesystem handed the freed inode to; and the schema itself catches
        both when `cp` writes another build's catalogue *over the live path* —
        `cp` keeps the inode and the copy keeps the marker, so the first two
        agree while the `tool` table is the old one, and a row it rejects then
        fails the tool list.  The DDL is what actually decides whether a write
        is accepted, so it is the check that cannot be satisfied by a copy.
        """
        if self._file_identity() != self._identity:
            return False
        marker = connection.execute("PRAGMA application_id").fetchone()[0]
        if marker != _APPLICATION_ID:
            return False
        present, reasons = self._tool_table(connection)
        return present and not reasons

    def _file_identity(self) -> tuple[int, int] | None:
        """Which file the path holds now, or `None` when it holds none.

        `st_ino` is the file index on Windows and the inode on POSIX.  **It is
        not an identity across a deletion**: the filesystem hands the freed
        inode to the next file created in that directory, so a replacement
        presents the same pair — which is why `_ensure_file` also reads the
        marker out of the file itself.
        """
        try:
            info = self.path.stat()
        except FileNotFoundError:
            return None
        return (info.st_dev, info.st_ino)

    def _ensure_schema(self) -> None:
        """Create the tables, on a file that is not this build's.

        **No migration layer, for the reason `db.py` gives for the turns**, and
        one thing more: the only column here that is not derived from a server
        is `load_status`, so a stale file costs the model its loaded set — one
        `tool_search` and a `func_tool_load` each to get back — where an upgrade
        in place would be a permanent second way to build these tables.  This
        deletes and rebuilds rather than reporting the stale file and asking a
        person to delete it, because a rebuild is a statement this layer can run
        itself, and the report is a log line naming the file.
        """
        connection = connect_to(self.path)
        try:
            with connection:
                self._apply_schema(connection)
        finally:
            connection.close()
        self._identity = self._file_identity()

    def _apply_schema(self, connection: sqlite3.Connection) -> None:
        """Make this connection's file one this build can write, and mark it so.

        The marker is written last: a file that lost the process halfway through
        the DDL carries no marker, so the next connection rebuilds it rather
        than trusting an incomplete catalogue.  It is written in *autocommit*
        (the `executescript` commits before it), which is what keeps a marked
        file from ever being a rolled-back one.
        """
        self._rebuild_if_stale(connection)
        connection.executescript(_TOOL_SCHEMA)
        connection.execute(f"PRAGMA application_id = {_APPLICATION_ID}")

    def _rebuild_if_stale(self, connection: sqlite3.Connection) -> None:
        """Empty a `tool` table that is not the one this code writes.

        Checked against the DDL rather than a version number, because the DDL is
        what actually decides whether an INSERT is accepted: `CREATE TABLE IF
        NOT EXISTS` never touches an existing table, so a file from another
        build keeps its own columns and its own `CHECK` for as long as it lives.
        Both directions are checked — a missing column cannot answer a query and
        an unknown one is a leftover nothing maintains.
        """
        present, reasons = self._tool_table(connection)
        if not present or not reasons:  # no table yet: the schema creates it
            return
        logger.warning(
            "%s holds a tool catalogue this build does not write (%s); it is "
            "rebuilt from the servers, which costs the model whatever it had "
            "loaded",
            self.path,
            "/".join(reasons),
        )
        # **One transaction, because SQLite does not roll DDL back** — a `DROP`
        # issued with no transaction open runs in autocommit, so a rebuild that
        # failed halfway through its list of five left some tables gone and the
        # rest standing, which is a catalogue with no keyword index and rows
        # nothing can read.  The `executescript` that follows commits this.
        begin_rebuild(connection)
        for table in ("tool_fts", "tool", "tool_chunk", "tool_vec", "meta"):
            connection.execute(f"DROP TABLE IF EXISTS {table}")

    def _tool_table(self, connection: sqlite3.Connection) -> tuple[bool, list[str]]:
        """Whether a `tool` table is there, and why it is not this build's.

        Shared by the open check (`_rebuild_if_stale`) and the per-connection
        identity check (`_holds_our_file`), so a copied-over file is judged by
        the same rule that would rebuild it.
        """
        columns = {
            str(row["name"]) for row in connection.execute("PRAGMA table_info(tool)")
        }
        if not columns:
            return False, []
        ddl = str(_table_ddl(connection, "tool") or "")
        missing = sorted(_TOOL_COLUMNS - columns)
        unexpected = sorted(columns - _TOOL_COLUMNS)
        short = [
            f"no {column} value {'/'.join(sorted(wanted - allowed))}"
            for column, wanted in _CHECKED_DOMAINS.items()
            if (allowed := _check_values(ddl, column)) is not None and wanted - allowed
        ]
        reasons = [
            *(f"no {name} column" for name in missing),
            *(f"unknown {name} column" for name in unexpected),
            *short,
        ]
        return True, reasons

    # --- what the hub writes --------------------------------------------------

    async def merge(
        self,
        source: str,
        category: str,
        rows: Sequence[Mapping[str, Any]],
        *,
        embedder: Embedder,
    ) -> dict[str, Any]:
        """Merge one source's whole tool list into the catalogue.

        **Five outcomes**: a name that is not here is *added*, one the source
        dropped is *deleted*, one whose columns changed is *updated*, one that
        was not `enabled` and whose source is answering again is *reconnected*,
        and one already identical is *left alone*.  A steady state — the hub
        asks before every model call — therefore touches no row at all, which
        matters because the keyword document is rewritten with every write.

        **`name` is the row's identity, and two sources cannot own one.**  That
        is the primary key's rule and not a convention: a name is what the model
        calls, what a vector belongs to, and what the merge matches on, so an
        incoming name another source already owns is refused rather than written
        over — silently replacing somebody's tool is how a model calls `search`
        and reaches a different server than the one it read about.

        **The load state is the model's, and a merge never touches it.**  A new
        row gets the seed this module decides (`_seed`); a row that exists keeps
        whatever it says, so a server relisting its tools cannot unload one the
        model is holding.  `status` is the other half of that: a source that
        answers has usable tools, so rows that were `error` go back to `enabled`
        — that, and not the load state, is what a merge may move.

        **Rows and vectors are written together, in one transaction.**  The
        embedding is a call to a model, so it happens between the two halves —
        planned, embedded, then applied — and a merge that cannot embed stores
        nothing rather than storing rows the semantic leg could never find.  That
        is the turn store's arrangement, for the turn store's reason.

        Returns `{inserted, updated, reconnected, purged, skipped}`.

        Raises:
            ValueError: If `category` is not one of `CATEGORIES`, or if a name
                belongs to another source.  Both are facts about the caller's
                input, and the second is a naming problem the caller can fix —
                so it fails this source's list rather than the whole catalogue.
        """
        plan = await off_loop(self._plan, source, category, rows)
        # Before anything is written: a vector needs a table, the table needs a
        # width, and only the embedder knows the width.  One read of `meta` once
        # it is there.
        await off_loop(self.ensure_index, embedder)
        vectors = await embed_rows(plan["documents"], embedder, noun="tool")
        applied = await off_loop(self._apply, plan, vectors)
        # **A merge that changed nothing is a DEBUG fact.**  An INFO line per
        # unchanged source floods the log on a repeated start-up; the counts
        # stay on the INFO line when anything actually moved.
        changed = plan["inserts"] or plan["updates"] or plan["purged"]
        logger.log(
            logging.INFO if changed else logging.DEBUG,
            "%s: %d tool(s) — %d added, %d changed, %d deleted, %d unchanged",
            source,
            len(plan["incoming"]),
            len(plan["inserts"]),
            len(plan["updates"]),
            len(plan["purged"]),
            plan["skipped"],
        )
        return applied

    def _plan(
        self,
        source: str,
        category: str,
        rows: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """The difference between what a source offers and what is stored.

        Read-only, and separate from the write for the reason the write is
        separate from the read: what has to be embedded is known only after the
        comparison, and the embedding belongs on the event loop with the notes
        of the file made before it.  Nothing is written until all of it is
        known, so a refused merge leaves the catalogue exactly as it was.
        """
        if category not in CATEGORIES:
            raise ValueError(unknown_category(category))
        inserts: list[dict[str, Any]] = []
        updates: list[dict[str, Any]] = []
        reconnected: list[str] = []
        documents: list[tuple[str, str]] = []
        skipped = 0
        #: The names this listing offers, each with the remote name it came
        #: from — the second half is what tells a repeated row from two tools a
        #: provider's alphabet forced onto one name.
        incoming: dict[str, str] = {}

        with self._connect() as connection:
            existing = {
                str(row["name"]): _tool_dict(row)
                for row in connection.execute(
                    "SELECT * FROM tool WHERE source_id = ?", (source,)
                )
            }
            owned_elsewhere = {
                str(row["name"]): str(row["source_id"])
                for row in connection.execute(
                    "SELECT name, source_id FROM tool WHERE source_id != ?", (source,)
                )
            }
            for row in rows:
                name = str(row.get("name") or "")
                # **Whitespace is no name either.**  Such a row yields no chunk,
                # and `sync_indexes` selects rows with no chunk row again and
                # again — one such tool from any source hung every turn of every
                # home, on one core, with nothing said.
                if not name.strip():
                    skipped += 1
                    continue
                if name in owned_elsewhere:
                    raise _name_taken(name, owned_elsewhere[name])
                remote = str(row.get("remote_name") or name)
                if name in incoming:
                    if remote != incoming[name]:
                        # Two remote tools, one provider-legal name.  Only the
                        # first would be recorded, and a call to that name would
                        # reach it — the other tool would be unreachable with
                        # nothing saying it existed (`_names_collide`).
                        raise _names_collide(name, source, incoming[name], remote)
                    # One list naming one tool twice, which is not a collision.
                    logger.warning(
                        "%s listed %s twice in one list; keeping the first",
                        source,
                        name,
                    )
                    skipped += 1
                    continue
                incoming[name] = remote
                # **The text columns go through `storable`.**  A lone surrogate
                # in a description is the same answer text the turn store
                # normalises, and one of them used to fail the whole insert —
                # which stores none of the source's tools rather than one bad
                # one.  The name is left as written: it is the identity the
                # model calls, and a name that cannot be encoded is the source's
                # protocol violation rather than this row's prose.
                fields = {
                    "name": name,
                    "description": storable(str(row.get("description") or "")),
                    "category": category,
                    "source_id": source,
                    "remote_name": storable(str(row.get("remote_name") or name)),
                    "schema": storable(str(row.get("schema") or "")),
                }
                # **A row may carry its own verdict.**  Every other row's status
                # is the *runtime's* — `source_state` is the only writer, because
                # whether a server is up is not something a config can say.  A
                # family with no connection is the exception: there is no state
                # to read off a link, so the declaration is the authority.  A
                # `cli:` entry that is switched off mirrors `disabled`; a
                # `SKILL.md` that cannot be read mirrors `error`; a job that will
                # not load mirrors `error`.
                verdict = str(row.get("status") or "")
                own_verdict = verdict in STATUSES
                if own_verdict:
                    fields["status"] = verdict
                previous = existing.get(name)
                if previous is None:
                    load_status = self._seed(category, name)
                    entry = {
                        **fields,
                        "status": fields.get("status", STATUS_ENABLED),
                        "load_status": load_status,
                        # The list's stamp, and only that one: a row nobody has
                        # called yet has no call to record, and `''` is what
                        # says so — see `touch`.
                        "last_loaded": now() if load_status == LOADED else "",
                        "last_used": "",
                    }
                    inserts.append(entry)
                    documents.append((name, tool_document(entry)))
                    continue

                moved = {
                    column: value
                    for column, value in fields.items()
                    if previous[column] != value
                }
                if moved:
                    updates.append({**previous, **fields, "moved": sorted(moved)})
                    # A moved description or schema is a moved document: those
                    # are both `tool_document` reads, so the vector must be
                    # remade.  Anything else (a `remote_name`, a status) leaves
                    # the document identical, and re-embedding it would buy the
                    # same text at the price of a call.
                    if moved.keys() & {"description", "schema"}:
                        documents.append((name, tool_document(fields)))
                # Except a row that stated its own: a merge re-enables what an
                # older *config* switched off, and for a family with no
                # connection the declaration is the thing that just spoke — so
                # re-enabling a `cli:` entry the operator has switched off would
                # undo the setting on every search.
                if previous["status"] != STATUS_ENABLED and not own_verdict:
                    reconnected.append(name)
                if not moved and previous["status"] == STATUS_ENABLED:
                    skipped += 1

        return {
            "incoming": incoming,
            "inserts": inserts,
            "updates": updates,
            "reconnected": reconnected,
            "purged": sorted(name for name in existing if name not in incoming),
            "documents": documents,
            "skipped": skipped,
        }

    def _apply(
        self, plan: Mapping[str, Any], vectors: Mapping[str, list[list[float]]]
    ) -> dict[str, Any]:
        """Write the plan, and the vectors it earned, in one transaction.

        Everything a merge does to the file happens here: the rows, the keyword
        documents, the vectors, and the deletions.  So the catalogue a reader
        sees is always a whole source's list as of one moment — never a tool
        that is stored but unindexed, or a vector whose row is gone.
        """
        inserted: list[str] = []
        updated: list[str] = []
        with self._connect(write=True) as connection:
            for entry in plan["inserts"]:
                try:
                    cursor = connection.execute(
                        "INSERT INTO tool(name, description, category, source_id,"
                        " remote_name, schema, status, load_status,"
                        " last_loaded, last_used)"
                        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            entry["name"],
                            entry["description"],
                            entry["category"],
                            entry["source_id"],
                            entry["remote_name"],
                            entry["schema"],
                            entry["status"],
                            entry["load_status"],
                            entry["last_loaded"],
                            entry["last_used"],
                        ),
                    )
                except sqlite3.IntegrityError as exc:
                    # **The plan and the insert are two halves, and this is the
                    # seam between them.**  Another merge claimed the name after
                    # `_plan` read the owners, so the primary key says no.  That
                    # is the same refusal `_plan` raises, not a catalogue that
                    # stopped working — read as the latter, it would fail every
                    # turn's list and name the wrong culprit while the winner's
                    # rows sit fine.  The write is a transaction, so raising
                    # here rolls back this merge and leaves the winner whole.
                    owner = connection.execute(
                        "SELECT source_id FROM tool WHERE name = ?", (entry["name"],)
                    ).fetchone()
                    if owner is None:  # not the name collision: a real fault
                        raise
                    raise _name_taken(
                        str(entry["name"]), str(owner["source_id"])
                    ) from exc
                rowid = _rowid(cursor, what=f"the tool {entry['name']!r}")
                self._index(connection, rowid, entry)
                _write_tool_vectors(
                    connection, str(entry["name"]), vectors.get(entry["name"], [])
                )
                inserted.append(str(entry["name"]))

            for entry in plan["updates"]:
                name = str(entry["name"])
                sets = [f"{column} = ?" for column in entry["moved"]]
                values = [entry[column] for column in entry["moved"]]
                connection.execute(
                    f"UPDATE tool SET {', '.join(sets)} WHERE name = ?",
                    [*values, name],
                )
                rowid = int(
                    connection.execute(
                        "SELECT rowid FROM tool WHERE name = ?", (name,)
                    ).fetchone()["rowid"]
                )
                self._index(connection, rowid, entry)
                if name in vectors:
                    _write_tool_vectors(connection, name, vectors[name])
                updated.append(name)

            for name in plan["reconnected"]:
                # No `status != 'disabled'` guard here, and that is deliberate: a
                # merge only ever runs for a source that has just answered, and
                # a source that answers is one the config connects — so a row
                # left `disabled` by an older config is a row whose switch has
                # been turned back on.
                connection.execute(
                    "UPDATE tool SET status = ? WHERE name = ? AND status != ?",
                    (STATUS_ENABLED, name, STATUS_ENABLED),
                )

            self._delete(connection, plan["purged"])

        return {
            "inserted": inserted,
            "updated": updated,
            "reconnected": list(plan["reconnected"]),
            "purged": list(plan["purged"]),
            "skipped": int(plan["skipped"]),
        }

    def _seed(self, category: str, name: str) -> str:
        """What a tool's load state is when it is first seen.

        **The operator's list decides, and nothing else does.**  A name in
        `tool_schema.tool_load.autoload` starts in the model's list, and neither the budget
        nor the model's own unload will take it back; everything else — a
        plugin's tools included — is on demand.  A plugin used to be loaded in
        full because its tools were few; they are not few any more, and one of
        its tools a model never calls is a prompt spent on every request.  The
        list is also why the old `autoload: true` on a server is gone: the
        decision belongs to a tool, not to the server that happens to offer it.

        The required names are in that list by construction (`REQUIRED_AUTOLOAD`;
        the config refuses a list without them), so the tools the system works by
        never depend on this branch being remembered here.

        A new row is the only thing this decides.  Discovery never puts a tool
        into the model's list by itself, and it never takes one out — the boot
        pass (`seed_autoload`) is the one place the operator's baseline is
        applied to rows that already exist.
        """
        if category in (SKILL, CLI):
            # Neither has a load state at all: a skill is a document the hub
            # reads and a command is a program already installed, so "not loaded
            # yet" would be a promise about a step that does not exist — and
            # `load_status='n/a'` is what `tool_search`'s own filter and the
            # column's documentation both say these two carry.  It is also what
            # keeps them out of the model's list: the gate is the function
            # categories, so a row can be findable without being callable.
            return NOT_APPLICABLE
        return LOADED if name in self.autoload else UNLOADED

    def _index(
        self, connection: sqlite3.Connection, rowid: int, fields: Mapping[str, Any]
    ) -> None:
        """Rewrite one row's keyword document, in the caller's transaction.

        Deleted and inserted rather than updated, because an FTS5 row has no
        `UPDATE` that replaces its text: what a row is found by is a whole
        document, and writing the new one is the only way to stop the old one
        being a hit.
        """
        connection.execute("DELETE FROM tool_fts WHERE rowid = ?", (rowid,))
        # Built from `_FTS_FIELDS` rather than spelled out, so the insert and the
        # DDL cannot disagree about the column list: the last change to one and
        # not the other is the "5 columns but 6 values" failure of a shape change.
        columns = ", ".join(_FTS_FIELDS)
        marks = ", ".join("?" * (len(_FTS_FIELDS) + 1))
        connection.execute(
            f"INSERT INTO tool_fts(rowid, {columns}) VALUES ({marks})",
            (
                rowid,
                *(
                    textindex.normalize(str(fields.get(field) or ""))
                    for field in _FTS_FIELDS
                ),
            ),
        )

    def _delete(self, connection: sqlite3.Connection, names: Sequence[str]) -> None:
        """Remove rows, and everything derived from them, explicitly.

        Not by trusting the foreign key's cascade: SQLite does not enforce
        foreign keys unless it is asked to, and a chunk row whose tool is gone is
        a search that returns a name nothing can resolve.  Takes a connection so
        that a merge's deletions happen in the merge's transaction — the rows it
        wrote and the rows it removed are one change to the file.
        """
        if not names:
            return
        # Chunked like every other statement that binds a caller-sized list
        # (`slife2.libs.store.index.chunks`): `forget_source` and `reset` hand
        # this *every* name of a source, and an `mcp:` entry can carry four
        # figures of tools — an `IN (…)` with more values than SQLite accepts
        # raises `OperationalError` and leaves the source's rows in place.
        for chunk in chunks(names):
            marks = _marks(chunk)
            _clear_vectors(connection, chunk)
            connection.execute(
                f"DELETE FROM tool_fts WHERE rowid IN"
                f" (SELECT rowid FROM tool WHERE name IN ({marks}))",
                list(chunk),
            )
            connection.execute(f"DELETE FROM tool WHERE name IN ({marks})", list(chunk))

    def set_source_state(self, source: str, state: str) -> int:
        """Record the verdict on one source: `enabled`, `error` or `disabled`.

        Called when a source has answered, when a link failed or a connect would
        not start — and, since the process that holds a source is the one that
        reads the section it was configured in, when the operator has switched it
        off.  It is a *verdict* and not a connection state: what it says is
        whether the thing behind those rows is reachable, which is the only thing
        either side can act on.

        **It never touches a switched-off source.**  `disabled` is a standing
        answer and the other two are about *now*: a server the operator turned
        off cannot become `error` because somebody tried to reach it, and one
        that comes back cannot resurrect a row the config switched off — which is
        why that arm is in the `WHERE` and not up to the caller.
        """
        if state not in (STATUS_ENABLED, STATUS_ERROR, STATUS_DISABLED):
            raise ValueError(
                f"{state!r} is not a verdict; use enabled, error or disabled"
            )
        with self._connect(write=True) as connection:
            cursor = connection.execute(
                "UPDATE tool SET status = ? WHERE source_id = ? AND status != ?",
                (state, source, STATUS_DISABLED),
            )
        return int(cursor.rowcount)

    def forget_source(self, source: str) -> list[str]:
        """Delete every row of one source, and everything derived from them.

        **The other answer to "its entry is gone", and the one a verdict is
        not.**  `set_source_state` is about a source that is *there* — a server
        that is down, an entry the operator switched off — and it leaves the
        rows standing on purpose, because those are tools the model wants back
        the moment it answers.  A source the config no longer names is the case
        the boot pass already singles out as "the rows nothing will ever speak
        for again", and marking it was one step short of the conclusion: an
        `error` row is still found by a search, still ranked by the semantic
        leg, still counted by the budget, and `func_tool_load` refuses it with
        "the server that owns it is not answering" — a true sentence about a
        link, and the wrong one about a server that is not there at all.

        Deleting is the truth about an entry taken out of its section, and it is
        what re-adding one rebuilds: a merge writes the whole list, so the rows
        come back with their vectors the first time the holding plugin declares
        the source again.

        Returns the names removed — for the log line, and so a caller can say
        what went rather than only that something did.
        """
        with self._connect(write=True) as connection:
            names = [
                str(row["name"])
                for row in connection.execute(
                    "SELECT name FROM tool WHERE source_id = ?", (source,)
                )
            ]
            self._delete(connection, names)
        return names

    def reset(self) -> dict[str, int]:
        """Forget what this config can no longer justify — run at open.

        A verdict is a statement about *now*, and this file outlives the process
        that wrote it, so some of what it holds is about a moment that has
        passed.  One of those this process can speak to on its own: a source
        **it cannot name at all** has no entry in the config any more, so
        nothing will ever declare it again — and that is `forget_source`, the
        rows and their vectors gone rather than marked.  An entry somebody
        deleted must stop being a search hit at the next start as well as during
        the run, or "removed" would mean "hidden until next time", and
        `Upstream.declare` covers the other moment.

        **Everything else is left alone, deliberately.**  A source this process
        can name is one the hub is about to ask about, and whether it is
        answering is the hub's to say — it is the party that asks, and it writes
        the verdict when a source answers, when one is switched off and when a
        link fails.  Touching those rows here would be this file guessing at a
        fact it cannot observe, and the guess would be visible: a db restarted
        under a running hub would report every tool as unusable while the model
        was still holding and calling them.

        **`known` is therefore every name the config carries, and not the peers
        alone** — more so than when the wrong answer was a mark.  A source held
        by a plugin is named over the wire, but this runs *before* any wire — so
        a boot pass told about the plugins only reads every `mcp:` entry as a
        source that has gone, and the window it opens is not the moment the
        docstring above admits to: it lasts until the holding plugin has
        started, connected to that entry and declared it, which for a section of
        twenty `npx` servers is tens of seconds.  Inside it a search reports
        those tools `error` and `func_tool_load` refuses them — "its owner is not
        answering", about a server that is answering — and when the declaration
        lands it re-enables every row one at a time, so the log of a restart is
        "239 changed" about a catalogue nothing changed.  A deletion is worse
        than that mark was: a mark the next declaration writes back costs a
        noisy restart, and a deletion costs a restart that re-embeds every one
        of those tools.  `slife2.plugins.toolhub.server.configured_sources` is the set; what
        this must not be given is a source the config has *dropped*, because
        that is precisely the stale row this exists to forget.

        **A store nobody told which sources the config carries forgets
        nothing.**  `known` of `None` is that caller, and it gets the answer a
        process that has not read the config deserves: `{"forgotten": 0}`.  The
        alternative — treating "not told" as "the config carries none" — is a
        boot pass that deletes every `plugin`, `mcp` and `rest` row in the file
        and their vectors, which is the one thing here that cannot be undone by
        asking a server again (it re-embeds them).  A store that was told
        nothing does not run this on the way up at all — `ToolStore.__init__`
        has the argument — but a *caller* naming this method has asked for the
        pass, so it keeps the meaning an empty set has always had.
        """
        if self.known is None:
            # **Not told is not told "none".**  Collapsing `None` to an empty set
            # makes this pass delete every `plugin`, `mcp` and `rest` row of a
            # file nobody described; `__init__` declines to run it for that store,
            # and this method keeps the state that says so (SDD Appendix C).
            return {"forgotten": 0}
        known = self.known
        with self._connect(write=True) as connection:
            where = f"category IN ({_in_list(FUNCTION_CATEGORIES)})"
            if known:
                where += f" AND source_id NOT IN ({_marks(known)})"
            names = [
                str(row["name"])
                for row in connection.execute(
                    f"SELECT name FROM tool WHERE {where}", sorted(known)
                )
            ]
            self._delete(connection, names)
        return {"forgotten": len(names)}

    def seed_autoload(self) -> dict[str, int]:
        """Load the names `tool_schema.tool_load.autoload` names that are not loaded yet.

        **The list is a floor, not an overwrite.**  A name on it is loaded if it
        was unloaded — including one the model unloaded in an earlier session,
        because every process starts from this baseline.  A name already loaded
        is left untouched, and a name the list does *not* name keeps whatever
        state it has: the loaded set is the model's after the first start, and
        editing the operator's list must not take a tool out of it behind the
        model's back.

        **What leaving the list changes is protection, not loading.**  The name
        stops being kept from the budget (`evict`) and stops being refused to
        the model's own unload; it stays loaded until one of those two moves it.
        This runs once per open, and `reconfigure` runs the same pass for a
        store that is already open, so an edited list reaches rows that exist.

        Only names with a load state move; a skill or a command has none.  A
        name with no row does nothing: the list may name a tool whose server has
        not answered yet, and the next merge seeds it loaded (`_seed` reads the
        same set).  A store nobody told which sources the config carries does
        not run this — `known` of `None` is a process that has not read a
        config, and the list it would enforce is one it was never given.
        """
        if self.known is None:
            return {"loaded": 0}
        loaded = 0
        stamp = now()
        with self._connect(write=True) as connection:
            for chunk in chunks(sorted(self.autoload)):
                cursor = connection.execute(
                    f"UPDATE tool SET load_status = ?, last_loaded = ?"
                    f" WHERE name IN ({_marks(chunk)}) AND load_status = ?"
                    f" AND category IN ({_in_list(FUNCTION_CATEGORIES)})",
                    # **The names before the `load_status` filter.**  The
                    # placeholders are the two SET values, then the `name IN`
                    # list, then the WHERE's state; one out of order updates
                    # nothing and a name the model unloaded never reloads.
                    (LOADED, stamp, *chunk, UNLOADED),
                )
                loaded += int(cursor.rowcount)
        if loaded:
            logger.info("tool_schema.tool_load.autoload: %d tool(s) loaded", loaded)
        return {"loaded": loaded}

    def reconfigure(
        self,
        *,
        threshold: int,
        autoload: Iterable[str],
        known: Iterable[str] | None,
    ) -> None:
        """Apply an edited `tool_load` or source list to a store already open.

        **The hub keeps one store per home for as long as it lives**, so an edit
        to the caller's `slife2.yaml` used to reach every reader except this one:
        the budget and the boot pass were fixed at construction, and restarting
        the *agent* reuses the shared hub — so the edit only took effect when the
        machine's daemons were restarted, which is not something a person editing
        one home's file can do for the hub serving the others.

        The pass is `seed_autoload`'s, so an edited list loads what it names and
        leaves every other state alone, exactly as it would at a start; `reset`
        is re-run for the rows a source the config no longer names would
        otherwise leave standing.
        """
        self.threshold = max(1, int(threshold))
        self.autoload = frozenset(str(name) for name in autoload)
        self.known = None if known is None else frozenset(str(name) for name in known)
        if self.known is not None:
            self.reset()
            self.seed_autoload()

    def set_load(self, name: str, load_status: str) -> dict[str, Any]:
        """Flip one row's load state, and say what happened.

        The answer is a *fact* — one of a closed set of words — and not a
        sentence: what a refusal means to a model is the caller's to phrase, and
        this layer has no business writing prose.  The facts are `unknown` (no
        such row), `no_load_state` (a skill is a document, not something to
        load), `disabled` and `error` (its owner is switched off, or is not
        answering), `already` (it is where the caller wants it), and the two
        states themselves when the row moved.

        The guards are checked here rather than by the caller so that "cannot be
        loaded" is one statement in one place — and so that the row returned is
        the row *after* the move, which is what makes the answer worth reading.

        **A load stamps the list and nothing else.**  `last_loaded` moves and
        `last_used` does not, because loading is not a use: the model asked to
        *see* the tool, and the budget's ordering depends on the two staying
        apart.  See `touch`.
        """
        if load_status not in (LOADED, UNLOADED):
            raise ValueError(f"{load_status!r} is not a load state")
        with self._connect(write=True) as connection:
            row = connection.execute(
                "SELECT * FROM tool WHERE name = ?", (name,)
            ).fetchone()
            if row is None:
                return {"outcome": "unknown", "tool": None}
            found = _tool_dict(row)
            outcome = _load_outcome(found, load_status)
            if outcome not in (LOADED, UNLOADED):
                return {"outcome": outcome, "tool": found}
            bump = ", last_loaded = ?" if load_status == LOADED else ""
            values: list[Any] = [load_status]
            if load_status == LOADED:
                values.append(now())
            values.extend([name, load_status])
            connection.execute(
                f"UPDATE tool SET load_status = ?{bump}"
                " WHERE name = ? AND load_status != ?",
                values,
            )
            found["load_status"] = load_status
        return {"outcome": outcome, "tool": found}

    def touch(self, name: str) -> int:
        """Mark one row as *called* — the stamp the budget mostly evicts by.

        **Called, and not loaded**, which is the whole distinction `last_used`
        exists for.  The budget's question is which tools the model has stopped
        reaching for, and loading is not a use: a tool the model asked for by
        name five minutes ago is a better thing to keep than one it pulled in
        with a batch load this second.  Loading keeps its own stamp
        (`last_loaded`, written by `set_load` and by a new row's seed), and
        `evict` orders by whichever of the two is *newer* — so a tool that was
        just loaded is not the first victim either, which is the answer a
        strictly-called ordering would get wrong.

        **Every row, not only a loaded one.**  What the model called is a fact
        about the tool; the ordering takes the newer stamp, so a call recorded
        against a row nobody is holding cannot make it look older than it is,
        and it is *worth* recording — the model may call a name it found with
        `tool_search` without loading it, and that call is evidence about the
        tool the next eviction should see.
        """
        with self._connect(write=True) as connection:
            cursor = connection.execute(
                "UPDATE tool SET last_used = ? WHERE name = ?", (now(), name)
            )
        return int(cursor.rowcount)

    # --- what the hub reads ---------------------------------------------------

    def injectable(
        self, sources: Sequence[str], visible: Iterable[str] = ()
    ) -> dict[str, Any]:
        """The tools the model may be given now: loaded, and owned by a live source.

        **`sources` is the caller's, because liveness is the one thing this file
        cannot know.**  Which servers are connected is a fact about the hub's
        connections — its rule is that a source is usable when its tool list is
        in hand — and this file has no way to ask.  So the caller says which
        sources it is holding a list from, and this answers with those.

        **The row's `status` deliberately does not gate this.**  It is the
        record of the last verdict, which is what `tool_search` reports and what
        a person reads when something is missing; the *gate* is the live-source
        list, and the two disagreeing — a source that has just answered while
        its rows still carry the last `error` verdict — must not be able to
        empty the model's tool list.

        The budget is **not** enforced here.  It is enforced by `evict` when a
        load passes the cap, and a gate that also evicted would be trimming the
        list underneath a model that is still using it.
        """
        live = [str(name) for name in dict.fromkeys(sources)]
        if not live:
            return {"tools": []}
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM tool WHERE {_injectable_sql(live, visible)} ORDER BY name",
                live,
            ).fetchall()
        return {"tools": [_tool_dict(row) for row in rows]}

    def evict(
        self, sources: Sequence[str], visible: Iterable[str] = ()
    ) -> list[str]:
        """Trim the loaded set to `threshold`, least recently *used* first.

        **Use, with the load as the fallback, and not the load alone.**  The
        ordering key is the newer of the two stamps (`last_used`, which the hub
        writes after every call the model makes, and `last_loaded`, written when
        the row entered the list), so a tool the model has been calling outlives
        one that was merely loaded after it, while a tool loaded a moment ago
        and not yet reached for is not the first thing thrown away.  **The
        obvious rule — order by the load — is the one that gets it wrong**: a
        batch `func_tool_load` restamps everything it brings in, so the tools
        the model is actually working with, loaded long ago and called all turn,
        look like the oldest in the list.

        **Called by a load when it passes the cap.**  `load_tools` runs it after
        loading names so the list never grows past the budget between turns; the
        loaded set is rebuilt before every request, so trimming it at the gate
        would take away a tool the model had just loaded and was about to use.

        The victim is chosen among the tools the model is *holding* — the same
        rows `injectable` answers with — so a server that is down, or a row the
        config switched off, cannot absorb the budget by being counted and not
        injected.  **The names in `tool_schema.tool_load.autoload` are never victims**, and
        neither is anything else: a plugin's tools used to be exempt by
        category, which made the loaded set grow with every plugin and left the
        budget unable to meet its own cap.  The operator's list is now the whole
        of the protection — the tools loaded because somebody said so — and
        everything else is a candidate once it is no longer being called
        (SDD §7.1, and `seed_autoload` for the baseline this reads).

        **The count is of everything held, protected tools included**, and it
        is worth knowing what it means at the edges: a
        threshold below the number of tools named in `autoload` means the budget
        can never be met, and every evictable tool goes.  A sane threshold is
        well above them, which is why the default is a hundred.

        Returns the names it unloaded, which is what the caller reports.
        """
        live = [str(name) for name in dict.fromkeys(sources)]
        if not live:
            return []
        where = _injectable_sql(live, visible)
        with self._connect(write=True) as connection:
            held = int(
                connection.execute(
                    f"SELECT COUNT(*) FROM tool WHERE {where}", live
                ).fetchone()[0]
            )
            excess = held - self.threshold
            if excess <= 0:
                return []
            values = list(live)
            protected = "0"
            if self.autoload:
                wanted = sorted(self.autoload)
                protected = f"name IN ({_marks(wanted)})"
                values.extend(wanted)
            # `MAX` of the two **instants**: the newer event wins, so a call outranks
            # a later load and a load outranks an earlier one.  The strings are
            # local-offset ISO stamps, so comparing them as text is wrong in the
            # one case the format exists for — two writers in different offsets,
            # or the same machine in a fold — and the least-recently-used tool
            # would be the one the model used most recently (SDD §12.3).  Both
            # columns are `''` for "never", which `julianday` answers NULL for;
            # the coalesce makes that the oldest value rather than an
            # incomparable one.
            victims = [
                str(row["name"])
                for row in connection.execute(
                    f"SELECT name FROM tool WHERE {where} AND NOT ({protected})"
                    " ORDER BY MAX("
                    "COALESCE(julianday(last_used), 0), "
                    "COALESCE(julianday(last_loaded), 0)"
                    ") ASC, name LIMIT ?",
                    (*values, excess),
                )
            ]
            if not victims:
                return []
            # **The victim list is caller-sized**, because it is however far
            # over the budget the loaded set grew — a model loading its way
            # past a lowered threshold can put more than one statement's worth
            # of names here, and SQLite's bound parameter limit is not a
            # property of this query.  `chunks` is the same rule the other
            # list-binders in this store follow (SDD Appendix A rule 12).
            for piece in chunks(victims):
                connection.execute(
                    f"UPDATE tool SET load_status = ? WHERE name IN ({_marks(piece)})",
                    (UNLOADED, *piece),
                )
        logger.info(
            "%d tool(s) unloaded to stay under %d: %s",
            len(victims),
            self.threshold,
            ", ".join(victims),
        )
        return victims

    def route(self, name: str) -> dict[str, Any] | None:
        """The row for one advertised name, or `None` if there is no such tool.

        What a call needs and what the gate does not carry: which source owns
        the name, and what that source calls the tool itself.  A routed call is
        gated on there being an instance behind the name and **not** on the load
        state — loading is about what the model can *see*, and a name it just
        found with `tool_search` is a name it can use.
        """
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM tool WHERE name = ?", (name,)
            ).fetchone()
        return _tool_dict(row) if row else None

    def names(self) -> list[str]:
        """Every catalogued name, ordered — the error path's misspelling search.

        **Not a listing for a model** (`tool_search` is), and not paged: it is
        only asked when a name missed, where the answer is a suggestion or the
        fact that none is close.  The caller has the ratio logic
        (`slife2.libs.plugin.protocol.close_names`); this is the rows it runs over.
        """
        with self._connect() as connection:
            return [
                str(row[0])
                for row in connection.execute("SELECT name FROM tool ORDER BY name")
            ]

    def count(self) -> int:
        """How many tools this catalogue holds — **every category, every source**.

        **Not `source_counts`' sum, and the difference is the point.**  Those
        counts are the model-facing rows (`FUNCTION_CATEGORIES`) grouped by
        source, which is what `servers()` reports; a skill or a CLI entry is a
        row the catalogue holds and no server offered, and a count that left
        them out would be a smaller answer to "how many tools are there".
        (`CATEGORIES` is the whole of what a row may be.)

        **Load state does not enter it.**  Loading moves a row within the set;
        this is the size of the set.  Neither does a source's health: a server
        that is down keeps its rows on purpose (`merge` and `forget_source` argue
        that), and they are still tools the catalogue has — which is why a search
        can still find them.

        One `COUNT(*)` over the table, so it is cheap enough for a display to
        ask on the same path that reads the model's list.
        """
        with self._connect() as connection:
            return int(connection.execute("SELECT COUNT(*) FROM tool").fetchone()[0])

    def source_counts(self, sources: Sequence[str]) -> dict[str, dict[str, int]]:
        """Per source: how many tools it has, and how many the model holds.

        Two numbers because they answer two questions, and only the second is
        gated on liveness.  `tools` is what the source last offered — the answer
        to "why is my tool missing" when it is not the same as `loaded`, which is
        how many of them the model has in its list right now.  A source with
        ninety tools and none loaded is a healthy server, and saying so is the
        difference between a fault and a choice.

        **`loaded` is a fact about the model's list, and the column alone does not
        say it.**  A load is a decision the model made and it outlives the
        connection — that is the point of the column — so a server that is down
        leaves every one of its rows saying `loaded` while the gate hands the
        model none of them.  `sources` is the caller's for the reason `injectable`
        and `evict` state: liveness is a fact about connections, and this file
        holds none.  Quoting those rows as "the model has them now" would be the
        one number in `servers()` that contradicts `list_tools`.
        """
        live = [str(name) for name in dict.fromkeys(sources)]
        gate = f" AND source_id IN ({_marks(live)})" if live else " AND 0"
        where = f"category IN ({_in_list(FUNCTION_CATEGORIES)})"
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT source_id, COUNT(*) AS tools,"
                f" SUM(CASE WHEN load_status = '{LOADED}'{gate}"
                f" THEN 1 ELSE 0 END) AS loaded"
                f" FROM tool WHERE {where} GROUP BY source_id",
                live,
            ).fetchall()
        return {
            str(row["source_id"]): {
                "tools": int(row["tools"]),
                "loaded": int(row["loaded"]),
            }
            for row in rows
        }

    # --- finding a tool -------------------------------------------------------

    async def search(
        self,
        *,
        keywords: Sequence[str] = (),
        sentences: Sequence[str] = (),
        embedder: Embedder,
        limit: int = 10,
        category: str = "",
        source_id: str = "",
        status: str = "",
        load_status: str = "",
        unloaded_only: bool = False,
    ) -> dict[str, Any]:
        """Tools matching the *words* and the *sentences* given, best first.

        **Two inputs, because the two legs want different things**, and giving
        them the same string was the one thing that could not work: the keyword
        leg asks for every term it is handed, so a sentence — "take a screenshot
        of a web page" — demands six words at once and matches nothing, which is
        most of why a sentence-shaped search was really a semantic search.  The
        words go to `keywords` and meaning goes to `sentences`, either may be
        empty, and the fusion is the same one it always was.

        **The fusion decides the shortlist; the page is ordered by what the caller
        can see.**  Within one question the two legs are fused by rank, for the
        reason a turn search fuses its own: `bm25` is unbounded and depends on the
        corpus, a cosine depends on the model, and a rank is comparable by
        construction — so a row both legs found outranks one only one of them did.
        Across questions there is no such evidence, and the page order is not the
        fusion's anyway: it is *the words first, then the meaning*, both of which
        are on the page for the reader to check.  Ranking across questions instead
        gave each of them an alternating half of the page, so a second question
        the caller appended cost the first one five of its ten rows.

        **Several sentences are several *questions*, not one longer query.**  Not
        one string glued together, because that dilutes the vector; and not
        several lists under one fusion either.  What a caller can rely on is that
        **another question is another chance to be found, and cannot cost a row
        that an earlier one already found** — which the ordering above is what
        makes true, since adding a question can only add rows to the shortlist and
        a row's place no longer depends on which question found it.  They are one
        `embed` call whatever there are of them; the model is asked for a batch.

        **Both empty is refused, and the browse is `page`.**  A list of what
        exists is a different question with a different shape: it ranks nothing,
        it filters rather than matches, and it pages by `offset`.  Answering it
        here used to be a convenience, and it made one method two answers — the
        tool refused what the store quietly performed, and the store's version
        had the search's `limit` and none of a page's arithmetic.  One browse,
        in the method that is not looking for anything.

        The filters narrow and never decide: a search with a category is about
        that category, and one with `status='disabled'` is how "it exists but is
        switched off" becomes answerable rather than a guess.

        **`unloaded_only` means "not in the model's list", not an equality.**
        The clause is `load_status != 'loaded'`, so `n/a` — a skill or a CLI
        entry, which has no load state and is never in the list — is included.
        Writing it as `load_status = 'unloaded'` would silently drop both, and
        the caller asking for what it does not have would be shown neither.
        """
        limit = page_limit(limit, MAX_TOOL_PAGE)
        clauses, values = _tool_filters(
            category=category,
            source_id=source_id,
            status=status,
            load_status=load_status,
        )
        if unloaded_only:
            clauses.append(f"load_status != '{LOADED}'")
        if not keywords and not any(s.strip() for s in sentences):
            raise ValueError(
                "a search needs a word or a sentence; the catalogue's own "
                "listing is `ToolStore.page`"
            )

        # **A sentence is a question only the meaning leg can answer.**  A
        # corpus nobody has embedded under this model has no vector table; a
        # sentences-only search over it must fail rather than answer with
        # keyword rows that cannot match, while a keywords-only search still
        # answers and says `meaning: not_indexed` — the register's damage-is-
        # not-absence rule, applied to a derived index.
        requested_meaning = any(s.strip() for s in sentences)
        meaning_state = await off_loop(self._meaning_state)
        if requested_meaning and meaning_state != "ok":
            raise RuntimeError(
                f"{self.path}: the semantic index is not built, so a "
                f"sentences-only search has nothing to ask; run the sync (or "
                f"restart) to build it, or search by `keywords` instead"
            )

        # **The words are a sentence when they are all there is**, but a
        # keyword list with no term in it is no keyword leg.  The cabinet's
        # search states the same rule: the two are different inputs to the two
        # legs, and reading `keywords=[""]` beside a real sentence as the
        # second would throw the sentence away (`EmptyQuery` out of
        # `match_expression`).  With no sentence beside it there is nothing to
        # search with at all, and the refusal is the answer.
        #
        # It lives here because it is a fact about the search, not about the
        # tool: a second caller of this method must not have to remember it.
        expression = ""
        if keywords:
            try:
                expression = textindex.match_expression(list(keywords))
            except textindex.EmptyQuery:
                if not any(s.strip() for s in sentences):
                    raise
        if expression and not any(s.strip() for s in sentences):
            sentences = [" ".join(str(word) for word in keywords)]

        # **`MAX_SQL_VARS` is not a depth cap.**  It bounds how many values one
        # statement binds, and both the KNN's `k` and the keyword `LIMIT` are
        # plain numbers.  Capping the depth starved `unloaded_only` searches: a
        # machine with ~900 chunks of loaded tools filled the page with rows the
        # filter then dropped, and the answer was a confident empty page while
        # matching unloaded tools existed beyond it.
        # **The page, and no widening.**  The filters are applied inside the
        # semantic leg's KNN (its rowid restriction, `_nearest`), so a filtered-
        # out chunk occupies no place and `over` stays a multiple of what the
        # caller asked for.  Widening by the filtered chunks instead grew with
        # the corpus without bound and could pass `sqlite-vec`'s 4096-candidate
        # ceiling, which fails the whole search rather than answering it.
        over = limit * _OVERFETCH
        keyword_hits: list[int] | None = None
        if expression:
            keyword_hits = await off_loop(
                self._keyword_hits, expression, over, clauses, values
            )

        # **The shortlist, its numbers and its order are `fuse_shortlist`'s**,
        # so the cabinet puts its page together by the same rule this one does.
        queries, lists = await self._semantic_lists(
            sentences, embedder, over, clauses, values
        )
        # `fuse_shortlist` scores the shortlist through `_meaning_of`, which
        # opens a connection and computes cosines in Python — blocking work that
        # belongs off the hub's shared loop, like every other DB call here.
        ordered, meaning, worded = await off_loop(
            fuse_shortlist, lists, keyword_hits, queries, self._meaning_of
        )
        rows = await off_loop(self._rows_in_order, ordered, clauses, values, limit)

        # **Where the words are, for the rows they matched** — `schema` is the
        # one column of the five a row is indexed by that the line does not
        # print, so a row can be marked `matched your words` with nothing on the
        # line to check it against: a skill's whole playbook rides in `schema`,
        # and so do a tool's parameters.  A mark whose evidence cannot be seen is
        # a mark that cannot be checked, so the answer says which side it is on.
        page = [int(row["rowid"]) for row in rows]
        inline = (
            await off_loop(self._matched_in_line, expression, page) if worded else set()
        )
        return {
            "results": [
                _search_dict(
                    row,
                    meaning.get(int(row["rowid"])),
                    matched_in=(
                        None
                        if int(row["rowid"]) not in worded
                        else "line"
                        if int(row["rowid"]) in inline
                        else "rest"
                    ),
                )
                for row in rows
            ],
            "meaning": meaning_state,
        }

    def _meaning_state(self) -> str:
        """Whether the semantic leg can be asked: `ok` or `not_indexed`.

        **A recorded index whose table is gone is damage and raises**, the same
        answer `_nearest` gives; the two must not disagree about the same file.
        No vector table and no recorded identity is a corpus nobody has embedded
        under this model — an empty meaning leg that a keyword search may still
        answer around, but a sentence cannot.
        """
        with self._connect() as connection:
            if vector_table_gone(connection, vec_table="tool_vec", meta_table="meta"):
                raise RuntimeError(
                    f"{self.path}: the catalogue records a vector index but its "
                    "table is gone; restart to rebuild the index"
                )
            return "ok" if table_exists(connection, "tool_vec") else "not_indexed"

    def page(
        self,
        *,
        category: str = "",
        source_id: str = "",
        status: str = "",
        load_status: str = "",
        limit: int = 0,
        offset: int = 0,
    ) -> dict[str, Any]:
        """The catalogue as one page — the browse a search is not.

        **No ranking, because nothing here is a match.**  Every row a filter
        keeps is equally the answer to "what is installed", so the order is the
        page's own: category, then source, then name.  Source inside category is
        what makes "what does `arxiv` offer" a contiguous run rather than a
        scatter; the name is last because it is the primary key, which is what
        makes the order total — a page that ties would drop or repeat a row
        between two `offset`s, and paging is the one thing this answer exists to
        support.

        **Every category and every source, and every status.**  A skill, a CLI
        entry and a job are catalogue rows and belong in "what is installed"; a
        row whose source is switched off or not answering keeps its place with
        `status` saying which (`disabled`, `error`), because the alternative is a
        browse that hides the tools a model is looking for exactly when
        something is wrong.  `load_status` travels for the hub to render as
        `loaded`; this layer does not decide what a model is told.

        **`total` counts what the filters match, not the page.**  It is the
        whole answer to "is there more", and `offset` is how the rest is read —
        a cap announced, never applied quietly (SDD §7.6).

        **`status` and `load_status` are here although the model's tool does not
        offer them.**  They are the closed domains a caller diagnosing a
        catalogue asks by — "what is switched off", "what is not in the list" —
        and they were this browse's filters before the browse moved here from
        `search`.

        **A `limit` of zero or less is the default page, not one row and not the
        cap.**  The same convention every listing in this system uses
        (`slife2.libs.plugin.family.page_of`), and the reason it is a convention:
        a caller that names no size must not get the smallest legal page.
        """
        size, start = page_window(
            limit, offset, unset=DEFAULT_TOOL_PAGE, cap=MAX_TOOL_PAGE
        )
        clauses, values = _tool_filters(
            category=category,
            source_id=source_id,
            status=status,
            load_status=load_status,
        )
        where = filter_clause(clauses)
        with self._connect() as connection:
            # **One read snapshot for the count and the page**, because two
            # autocommit statements let a merge between them put a row on the
            # page that `total` did not count (or the reverse), and the page
            # boundary a caller computes from the two repeats or skips a row.
            # The turn store and the cabinet say the same at their own listing.
            connection.execute("BEGIN")
            total = int(
                connection.execute(
                    f"SELECT COUNT(*) FROM tool {where}", values
                ).fetchone()[0]
            )
            rows = connection.execute(
                f"SELECT * FROM tool {where}"
                " ORDER BY category, source_id, name LIMIT ? OFFSET ?",
                (*values, size, start),
            ).fetchall()
        return {
            "tools": [_listing_dict(row) for row in rows],
            "total": total,
            "limit": size,
            "offset": start,
        }

    def _matched_in_line(self, expression: str, rowids: Sequence[int]) -> set[int]:
        """Which of those rows hold the words in the columns the line prints.

        **The line prints four of the five columns a row is indexed by** — name,
        description, category and source_id — so `schema` is unshown, and
        `{name description category source_id}` is the scope whose miss means
        "the words are behind the line".  It used to be `{name description}`,
        and that was wrong about the renderer: a row whose words are in its
        category or its source_id was reported `rest`, and a reader told the
        evidence is behind the line looks for it in the parameters — the same
        uncheckable mark this function exists to prevent, one step along.
        `schema` carries something substantial — a tool's parameters, or for a
        skill the whole playbook (`tool_document` argues the column, and this is
        not the place it is what it says).

        The filter is a column-scoped `MATCH` rather than a token comparison in
        Python: what counts as a word here is `unicode61`'s answer, and a second
        implementation of that would disagree with the index at the edges — which
        is the same reason `normalize` and `terms` are one module.
        """
        if not rowids:
            return set()
        with self._connect() as connection:
            return {
                int(row["rowid"])
                for row in connection.execute(
                    "SELECT f.rowid AS rowid FROM tool_fts f"
                    f" WHERE tool_fts MATCH ? AND f.rowid IN ({_marks(rowids)})",
                    (
                        f"{{name description category source_id}} : ({expression})",
                        *rowids,
                    ),
                )
            }

    def _meaning_of(
        self, rowids: Sequence[int], queries: Sequence[Sequence[float]]
    ) -> dict[int, float]:
        """How close those rows are, by meaning, to the nearest thing asked.

        The cosine, computed from the vectors the index already holds — which is
        the same number and not a second derivation of it, and `meanings_by_cosine`
        is where that is argued.  The query is the store's own: a `tool_vec` row
        is a chunk, so which tool it belongs to is one join away, and the max
        over a tool's chunks is what stands for the tool.

        **A corpus that was never indexed has no table to read, and that is an
        empty answer.**  This is the second half of the rule `_nearest` states:
        the meaning leg answers empty and the keyword leg still answers.  A
        recorded index whose table is gone is damage, not that state, and raises.
        """
        if not rowids or not queries:
            return {}
        with self._connect() as connection:
            if vector_table_gone(connection, vec_table="tool_vec", meta_table="meta"):
                raise RuntimeError(
                    f"{self.path}: the catalogue records a vector index but its "
                    "table is gone; restart to rebuild the index"
                )
            if not table_exists(connection, "tool_vec"):
                return {}
            rows = connection.execute(
                "SELECT t.rowid AS rowid, v.embedding AS embedding"
                " FROM tool_vec v JOIN tool_chunk c ON c.id = v.rowid"
                " JOIN tool t ON t.name = c.name"
                f" WHERE t.rowid IN ({_marks(rowids)})",
                tuple(rowids),
            ).fetchall()
        return meanings_by_cosine(rows, "rowid", queries)

    def _keyword_hits(
        self, expression: str, limit: int, clauses: list[str], values: list[Any]
    ) -> list[int]:
        """Rowids by `bm25`, best first.

        The filters are applied in SQL rather than to the fused answer, which is
        the one place they can be exact: `rank` orders *every* match, so cutting
        to the limit afterwards still returns the best rows inside the filter.

        **And they are the *rows*', not the match's.**  `_tool_filters` builds
        unqualified clauses naming columns of `tool`, and `tool_fts` declares two
        of those names itself (`name`, `source_id`, `category`, `schema`), so a
        `JOIN tool` that put both tables in scope made every filtered keyword
        search fail with `ambiguous column name: category` — a crash, on the
        documented path ("a search with a category is about that category"),
        whose working siblings are the browse and the meaning leg.  A subquery
        keeps one table in scope for the `MATCH` and one for the filters, which
        is also the whole of what the join was for.
        """
        weights = ", ".join(str(weight) for weight in BM25_WEIGHTS)
        where = filter_clause(clauses)
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT rowid FROM tool_fts"
                f" WHERE tool_fts MATCH ?"
                f" AND rowid IN (SELECT rowid FROM tool {where})"
                f" ORDER BY bm25(tool_fts, {weights}) LIMIT ?",
                (expression, *values, limit),
            ).fetchall()
        return [int(row["rowid"]) for row in rows]

    async def _semantic_lists(
        self,
        sentences: Sequence[str],
        embedder: Embedder,
        k: int,
        clauses: list[str],
        values: list[Any],
    ) -> tuple[list[list[float]], list[list[tuple[int, float]]]]:
        """`(the query vectors, one ranked list each)`, out of **one** `embed`.

        A batch, which is what `search`'s docstring has always claimed and what
        a call per sentence did not do: three sentences were three round trips to
        the model, with the answer to each never looked at while the next was
        asked for.  Blank sentences are dropped before the call, so the caller's
        list and the answer line up by position.

        The vectors come back as well as the lists because the number a result
        shows is the meaning number of *every* row on the page, including rows
        the leg did not return — `search` asks `_nearest` again with a `k` that
        reaches them, and needs the same vectors to do it with.

        Each rowid carries `as_similarity(d)` — **a similarity, not a distance**,
        converted in `_nearest` and not again here.  That is what `_nearest`
        warns about below, and this method used to be the thing it was warning
        about: it took an already-converted similarity under a variable named
        `distance` and inverted it a second time, so the nearest tool carried the
        lowest score in a result a model reads.

        The **raw** sentences, not normalized ones: normalization is the keyword
        leg's rule, and it inserts a space between every pair of CJK characters,
        which is what makes them tokens there and is nonsense as text handed to a
        model.
        """
        wanted = [sentence for sentence in sentences if sentence.strip()]
        if not wanted:
            return [], []
        vectors = await checked_vectors(
            embedder,
            wanted,
            unit="sentences",
            so="this search cannot say what a tool is about",
        )
        return vectors, [
            await off_loop(
                self._nearest,
                sqlite_vec.serialize_float32(vector),
                k,
                clauses,
                values,
            )
            for vector in vectors
        ]

    def _nearest(
        self,
        query_vector: bytes,
        k: int,
        clauses: list[str],
        values: list[Any],
    ) -> list[tuple[int, float]]:
        """The KNN, the dedup it cannot do itself, and the filters.

        `k` counts *chunks*, and a tool with a long schema has several, so the
        best chunk per tool is what is kept — a KNN in `vec0` refuses the
        `GROUP BY` that would say so.

        **The filters are a `rowid IN (…)` restriction on the KNN**, the form
        `sqlite-vec` applies before it ranks (a plain `WHERE` on the virtual
        table is refused).  Filtering its answer afterwards let rejected
        chunks spend the `k` places and drop out, so a sentences-only search
        whose nearest chunks all belonged to filtered-out rows answered an
        empty page while matching rows existed beyond them; widening `k` by
        the rejected chunks repaid that but grew with the corpus, past the
        extension's 4096-candidate ceiling.  The name subquery keeps one table
        in scope, so a clause naming `name` cannot be ambiguous with
        `tool_chunk`'s.

        **Rows from two models cannot be ranked against each other, and this
        does not have to check.**  It used to say it skipped a vector of another
        width, and nothing did: what makes that impossible is `ensure_index`,
        which drops and rebuilds the whole table when the identity changes — so
        one table is one model's, and the width is fixed by its DDL.  A second
        guarantee here would be a second thing to keep true, for a state the
        first one cannot reach.
        """
        with self._connect() as connection:
            # **A store nobody has indexed has no vector table, and that is an
            # empty meaning leg.**  `_ensure_file` recreates the schema without
            # one (its width needs the embedder), and a corpus that has never
            # been embedded has nothing to answer by meaning.
            #
            # **A store that *recorded* an index and lost its table is not that
            # state.**  The identity is written in the same transaction as the
            # table, so the pair disagreeing means the table went outside a
            # rebuild — a failed migration, a hand edit, a file swapped under a
            # live hub.  Answering keyword-only would turn that damage into
            # "nothing matched by meaning", so it raises and `sync`/`index_status`
            # can be asked what happened.
            if vector_table_gone(connection, vec_table="tool_vec", meta_table="meta"):
                raise RuntimeError(
                    f"{self.path}: the catalogue records a vector index but its "
                    "table is gone; restart to rebuild the index"
                )
            if not table_exists(connection, "tool_vec"):
                return []
            window = (
                " AND v.rowid IN ("
                "SELECT c2.id FROM tool_chunk c2"
                f" WHERE c2.name IN (SELECT name FROM tool {filter_clause(clauses)}))"
                if clauses
                else ""
            )
            rows = connection.execute(
                "SELECT t.rowid AS rowid, t.name AS name, v.distance AS distance"
                " FROM tool_vec v JOIN tool_chunk c ON c.id = v.rowid"
                " JOIN tool t ON t.name = c.name"
                f" WHERE v.embedding MATCH ? AND k = ?{window}"
                " ORDER BY v.distance",
                (query_vector, k, *values),
            ).fetchall()
        nearest: dict[str, tuple[int, float]] = {}
        for row in rows:
            # `as_similarity`, the same conversion the turn store makes, and it
            # is not cosmetic that both make it: this one's number is printed in
            # a search result a *model* reads, and a model told "similarity 0.30"
            # for the nearest row and 0.70 for a worse one sorts them backwards.
            nearest.setdefault(
                str(row["name"]),
                (int(row["rowid"]), as_similarity(row["distance"])),
            )
        return list(nearest.values())

    def _rows_in_order(
        self,
        rowids: list[int],
        clauses: list[str],
        values: list[Any],
        limit: int,
    ) -> list[sqlite3.Row]:
        """Those rows, in the order they were ranked, filtered and cut.

        The query is `rows_in_order`, which is where the ordering, the
        re-applied filters and the cap on the bound list are argued; what is
        this store's own is the connection, because this is the call that runs
        on a thread hop.
        """
        with self._connect() as connection:
            return rows_in_order(
                connection,
                rowids,
                select="SELECT rowid AS rowid, * FROM tool",
                column="rowid",
                clauses=clauses,
                values=values,
                limit=limit,
            )

    # --- the derived indexes --------------------------------------------------

    async def sync_indexes(self, embedder: Embedder) -> dict[str, Any]:
        """Make both indexes agree with `embedder`, rebuilding what does not.

        Run at startup, before anything is served.  The things that can leave an
        index unreadable — text written by other rules, a different embedding
        model, a different width, a repointed endpoint — all arrive here as "the
        recorded identity is not the current one", and all take the same answer:
        build it again.  That is what makes a changed embedding model a rebuild
        rather than a migration, and it is one mechanism for all of them.

        This is also the only thing that embeds a row which lost its vector, for
        the reason it is the only thing that does so for turns: a merge embeds
        what it changed and nothing else.

        **The first start pays and the rest do not.**  A fresh identity — a new
        file, or a changed model — re-embeds every tool of every server, which
        is a real wait before anything is served; afterwards the identity
        matches, nothing is missing, and this is one read of `meta` and one
        query that returns no rows.
        """
        await off_loop(self._sync_text_index)
        await off_loop(self.ensure_index, embedder)
        # **A batch at a time, and the loop is what finishes the index.**  A
        # first start over a config with a published server in it is thousands
        # of tools, and one request carrying every one of them is the request
        # that times out — which fails the tool list rather than embedding the
        # rest, since the caller is the hub's own startup.  `SYNC_BATCH` is what
        # bounds a call, and the loop belongs here for the reason the cabinet
        # states: the store bounds, the caller finishes.
        #
        # It terminates because `_place` writes a chunk row for every tool it
        # was handed, and a row whose document strips to empty is not selected
        # (`tools_without_vectors`) — so a row that was selected is a row that
        # is no longer missing.  An empty answer is not the other way out:
        # `embed_rows` refuses an answer shorter than the batch, so the loop
        # ends either with every tool placed or with the failure named.
        placed = 0
        while True:
            missing = await off_loop(self.tools_without_vectors, SYNC_BATCH)
            if not missing:
                break
            vectors = await embed_rows(missing, embedder, noun="tool")
            await off_loop(self._place, vectors)
            placed += len(vectors)
        return {
            "vectors": placed,
            "identity": _vector_identity(embedder),
        }

    def ensure_index(self, embedder: Embedder) -> None:
        """Create the vector index, or rebuild it if its identity has changed.

        Cheap when it is current: one read of `meta`.  A rebuild here **drops
        the vectors** without re-embedding anything, because the caller is a
        reconcile that is embedding the rows it just wrote — putting the rest
        back is `sync_indexes`, and the two are separate for the same reason
        they are in the turn store.

        The rebuild is `slife2.libs.store.index.rebuild_vector_index`'s.  The
        other two callers use its default `index_meta`; this one passes
        `meta_table="meta"`, because the catalogue's file has called its table
        `meta` since before the other two existed.
        """
        identity = _vector_identity(embedder)
        with self._connect(write=True) as connection:
            rebuilt = rebuild_vector_index(
                connection,
                vec_table="tool_vec",
                chunk_table="tool_chunk",
                dimension=embedder.dimension,
                identity=identity,
                meta_table="meta",
            )
        if rebuilt:
            logger.info(
                "the tool index is built again for %s (%.60s)", self.path, identity
            )

    def _place(self, vectors: Mapping[str, list[list[float]]]) -> None:
        """Write a batch of vectors, in one transaction."""
        with self._connect(write=True) as connection:
            for name, rows in vectors.items():
                _write_tool_vectors(connection, name, rows)

    def _sync_text_index(self) -> None:
        """Rebuild the keyword index when what it holds or how it reads it moved.

        **Two levers, one stamp.**  `textindex.RULES_VERSION` is the shared one
        (what `normalize` and `terms` produce); `TOOL_FTS_VERSION` is this
        catalogue's (which fields the index holds and how they are weighted).
        Either changing means the stored index is the wrong index for its rows,
        and both are answered the same way: build it again.

        **A field-list change is a shape change, so this DROPs the table.**
        `DELETE` is enough for a rules change and not for a column that was
        added — the live FTS table would still have the old list, and the insert
        built from `_FTS_FIELDS` would fail on it.  The DDL is `_FTS_SCHEMA`, the
        same string the schema uses at open, so the two cannot drift.

        One condition, because the other case cannot happen: a row can only be
        missing from this index if the stamp says the rules match — and then it
        cannot be, since the row is indexed in the transaction that writes it.  A
        file with no stamp at all is the version-mismatch case, and is rebuilt
        whole.
        """
        stamp = f"{textindex.RULES_VERSION}|tool-fields/{TOOL_FTS_VERSION}"
        with self._connect(write=True) as connection:
            if index_meta(connection, "meta").get("text_version", "") == stamp:
                return
            # **The DDL goes inside the transaction.**  `sqlite3`'s legacy
            # control does not open one for a `DROP`/`CREATE`, so a failure
            # between the drop and the stamp commit left `tool_fts` empty with
            # the old version recorded — the exact DDL-rollback hazard
            # `begin_rebuild` exists for, and the other two rebuilds use it.
            begin_rebuild(connection)
            connection.execute("DROP TABLE IF EXISTS tool_fts")
            connection.execute(_FTS_SCHEMA)
            for row in connection.execute("SELECT rowid AS rowid, * FROM tool"):
                self._index(
                    connection,
                    int(row["rowid"]),
                    {
                        "name": str(row["name"]),
                        "description": str(row["description"]),
                        "category": str(row["category"]),
                        "source_id": str(row["source_id"]),
                        "schema": str(row["schema"]),
                    },
                )
            set_index_meta(connection, "meta", text_version=stamp)

    def tools_without_vectors(self, limit: int | None = None) -> list[tuple[str, str]]:
        """Rows the vector index does not hold, as `(name, document)`.

        Oldest first, so a first run embeds a server's tools in the order they
        were first seen rather than in whatever order the table happens to be
        in.  "Has no vector" means exactly one thing here — the row is new, or
        its text moved — because those are the only two paths that leave a row
        without one; a rebuild for a changed model leaves them all without one,
        which is how the same query fills the index back in.

        **A row whose document is empty owes no vector, and is not one of
        these.**  `merge` refuses a blank name, but a row written by an older
        build — or copied into the file — can still carry one, and
        `tool_document` of it is empty: `embed_chunks` drops every paragraph
        that strips to empty, so no sync could ever place a vector for it.  It
        would be selected again for ever, and `sync_indexes` would spin while
        the hub awaited it.  The filter is in Python for the reason the bound
        is: a `LIMIT` before it would count rows it is about to drop, and a
        batch of empty rows would end the caller's loop with rows still owed
        behind them (`TurnStore._turns_without_vectors` states the rule).

        `limit` is how many one call may carry, and the caller loops until this
        returns nothing (`sync_indexes`).  Bounded because a first run is every
        tool of every server, and one request for all of them is the request
        that times out.  The bound is applied after the filter, for the reason
        above.
        """
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT t.rowid AS rowid, t.name AS name, t.description AS description,"
                " t.schema AS schema FROM tool t"
                " LEFT JOIN tool_chunk c ON c.name = t.name"
                " WHERE c.id IS NULL"
                " ORDER BY t.rowid"
            ).fetchall()
        found = [
            (str(row["name"]), document)
            for row in rows
            if (document := tool_document(dict(row))).strip()
        ]
        return found[:limit] if limit else found


def _load_outcome(row: Mapping[str, Any], load_status: str) -> str:
    """What flipping one row's load state would do — the refusals, in order.

    Order matters for one case: a row can be `loaded` *and* unusable — its
    server went down after the model loaded it — and answering "already loaded"
    there would be a lie the model can see through, since nothing of it is in
    its list.  So the owner's state is asked first, and the answer is the reason
    rather than the state.
    """
    if row["category"] not in FUNCTION_CATEGORIES:
        return "no_load_state"
    if load_status == LOADED:
        if row["status"] == STATUS_DISABLED:
            return STATUS_DISABLED
        if row["status"] == STATUS_ERROR:
            return STATUS_ERROR
    if row["load_status"] == load_status:
        return "already"
    return str(load_status)


def _injectable_sql(sources: Sequence[str], visible: Iterable[str] = ()) -> str:
    """The gate, in SQL: a loaded function tool whose owner is live.

    Built from the constants rather than spelled out, so the SQL cannot drift
    from `FUNCTION_CATEGORIES` — the same reason `_CATEGORY_CHECK` is.

    **A name beginning with `_` is not injected** — with the exceptions in
    `MODEL_VISIBLE_HARNESS_TOOLS` plus *visible*, the selected
    `messages.live_context` policy's own harness tools
    (`MessagesPolicy.model_visible_tools()`).  It is a convention expressed as a
    name and not as a column: what makes a tool the machinery's is that the
    *machinery* calls it, and a fact about who calls a thing belongs on the
    thing, where both sides can read it without a second register to keep in
    step.  (`slife2.libs.turn.tools` is where the word is defined; the mark is
    about who calls it, and this filter is a *policy about the list* that mostly
    coincides with it.)

    **The exceptions are the harness pairs** — `_check_new_input` and the
    selected policy's two harness tools, each written into the conversation as
    a tool pair.  A pair names a tool, and a request whose history calls a tool
    its `tools` array does not declare is a 400 from the Responses and Messages
    backends.  A tool the model reads in its own history but cannot call would
    be inconsistent with itself, so each is injected, callable, and named the
    same way it is named here — and what qualifies one for this exception is
    being a pair.
    """
    names = sorted(MODEL_VISIBLE_HARNESS_TOOLS | set(visible))
    allowed = _in_list(names)
    return (
        f"category IN ({_in_list(FUNCTION_CATEGORIES)})"
        f" AND load_status = '{LOADED}'"
        f" AND source_id IN ({_marks(sources)})"
        f" AND (name NOT LIKE '\\_%' ESCAPE '\\' OR name IN ({allowed}))"
    )


def _tool_filters(
    *, category: str, source_id: str, status: str, load_status: str
) -> tuple[list[str], list[Any]]:
    """The optional filters of a search, as `(clauses, params)`.

    Each is an equality on a column whose domain is closed, so a caller that
    passes something else gets no rows rather than an error: a filter that
    matched everything because of a typo would be worse than one that matches
    nothing.
    """
    clauses: list[str] = []
    values: list[Any] = []
    for column, value in (
        ("category", category),
        ("source_id", source_id),
        ("status", status),
        ("load_status", load_status),
    ):
        if value:
            clauses.append(f"{column} = ?")
            values.append(str(value))
    return clauses, values


def _write_tool_vectors(
    connection: sqlite3.Connection, name: str, vectors: list[list[float]]
) -> None:
    """Place one tool's chunks, one vector each, under ids of their own.

    `slife2.libs.store.index.place_vectors` with this corpus's names on it, and
    `clear_first=True` is the whole of what the catalogue asks for beyond the
    turn store: a tool's row is *rewritten* when its schema or description
    moves, `tool_chunk.id` is a plain rowid SQLite hands out again, and a new
    chunk written over an old id would write a vector over one `tool_vec` still
    holds.  The delete is what makes re-embedding a row safe.
    """
    place_vectors(
        connection,
        chunk_table="tool_chunk",
        vec_table="tool_vec",
        key_column="name",
        row_key=name,
        vectors=vectors,
        what=f"a chunk of {name!r}",
        clear_first=True,
    )


def _clear_vectors(connection: sqlite3.Connection, names: Sequence[str]) -> None:
    """Forget the vectors of these tool rows, keeping the rows themselves.

    `slife2.libs.store.index.clear_vectors` with this corpus's names on it — the one place
    the catalogue calls it for several rows at once (`reset`), which is why the
    key is a list here and a single row in the two writers.
    """
    clear_vectors(
        connection,
        chunk_table="tool_chunk",
        vec_table="tool_vec",
        key_column="name",
        keys=names,
    )
