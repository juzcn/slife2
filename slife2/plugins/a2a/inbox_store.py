"""The durable approval inbox: one SQLite file per member.

**The file's job is the wait a restart must survive.**  An approval's turn can
park on a person for a shift; the in-memory table dies with the process, so a
request received before a restart is re-offered when an attended window joins
again.  Only approvals are written here: an ordinary task's bridge dies with
the process, and SDD §9.2 says so.

**The file is also how the plugin finds members**, the schedule ledger's road:
`paths.a2a_inbox_dbs` walks every home for `agents/*/a2a-inbox.db`.  There is
no migration: a file with a table this build does not declare is refused,
naming the file and the missing column, and is not touched.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from slife2.libs.store.db import StaleSchema
from slife2.libs.store.index import connection_to
from slife2.plugins.a2a.approval import ApprovalInfo
from slife2.plugins.a2a.inbound_store import InboundTask, iso_now
from slife2.plugins.a2a.states import TERMINAL_STATUSES

#: The outbound-approval states that still await the peer's verdict.  `sent`
#: is the request in flight; `timed_out` is the requester's wait over while the
#: peer may still answer and update the row.
_OPEN_OUTBOUND_STATES = frozenset({"sent", "timed_out"})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY, value TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS inbound_tasks (
    task_id TEXT PRIMARY KEY,
    peer TEXT NOT NULL,
    context_id TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL DEFAULT 'task',
    state TEXT NOT NULL,
    interrupt TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL DEFAULT '',
    variables TEXT NOT NULL DEFAULT '{}',
    message_id TEXT NOT NULL DEFAULT '',
    round INTEGER NOT NULL DEFAULT 1,
    seen_ids TEXT NOT NULL DEFAULT '[]',
    result TEXT NOT NULL DEFAULT '',
    result_parts TEXT NOT NULL DEFAULT '[]',
    question TEXT NOT NULL DEFAULT '',
    files TEXT NOT NULL DEFAULT '[]',
    approval_level TEXT NOT NULL DEFAULT '',
    signature_required INTEGER NOT NULL DEFAULT 0,
    response_topic TEXT NOT NULL DEFAULT '',
    correlation TEXT NOT NULL DEFAULT '',
    request_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS outbound_approvals (
    task_id TEXT PRIMARY KEY,
    peer TEXT NOT NULL,
    call_id TEXT NOT NULL DEFAULT '',
    action_class TEXT NOT NULL DEFAULT '',
    tool TEXT NOT NULL DEFAULT '',
    state TEXT NOT NULL,
    result TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

_INBOUND_COLUMNS = frozenset(
    {
        "task_id",
        "peer",
        "context_id",
        "kind",
        "state",
        "interrupt",
        "text",
        "variables",
        "message_id",
        "round",
        "seen_ids",
        "result",
        "result_parts",
        "question",
        "files",
        "approval_level",
        "signature_required",
        "response_topic",
        "correlation",
        "request_id",
        "created_at",
        "updated_at",
    }
)
_OUTBOUND_COLUMNS = frozenset(
    {
        "task_id",
        "peer",
        "call_id",
        "action_class",
        "tool",
        "state",
        "result",
        "created_at",
        "updated_at",
    }
)


@dataclass(frozen=True)
class OutboundApproval:
    """One approval this member asked another post for, as the file remembers it."""

    task_id: str
    peer: str
    call_id: str
    action_class: str
    tool: str
    state: str
    result: str
    since: str


class InboxStore:
    """One member's durable approval inbox, keyed by its own file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._agent = ""
        self._subagent = ""

    @classmethod
    def open(cls, path: Path, *, agent: str = "", subagent: str = "") -> InboxStore:
        store = cls(path)
        store._agent = agent
        store._subagent = subagent
        store._ensure_schema()
        return store

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with connection_to(self.path) as connection:
            yield connection

    def _ensure_schema(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            self._refuse_old_schema(connection)
            connection.executescript(_SCHEMA)
            for key, value in (("agent", self._agent), ("subagent", self._subagent)):
                if value:
                    connection.execute(
                        "INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)",
                        (key, value),
                    )

    def _refuse_old_schema(self, connection: sqlite3.Connection) -> None:
        for table, declared in (
            ("inbound_tasks", _INBOUND_COLUMNS),
            ("outbound_approvals", _OUTBOUND_COLUMNS),
        ):
            columns = {
                str(row["name"])
                for row in connection.execute(f"PRAGMA table_info({table})")
            }
            if not columns:
                continue
            missing = sorted(declared - columns)
            if missing:
                raise StaleSchema(
                    f"{self.path} predates this build's `{table}` columns (no "
                    f"{', '.join(missing)}); there is no migration — delete the "
                    f"file and let the approval be sent again"
                )

    @property
    def agent(self) -> str:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value FROM meta WHERE key = 'agent'"
            ).fetchone()
        return str(row["value"]) if row else ""

    @property
    def subagent(self) -> str:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value FROM meta WHERE key = 'subagent'"
            ).fetchone()
        return str(row["value"]) if row else ""

    # ── inbound ─────────────────────────────────────────────────────────

    def record_inbound(
        self,
        task: InboundTask,
        *,
        response_topic: str,
        correlation: str,
        request_id: str,
        text: str,
        variables: dict[str, str],
    ) -> None:
        """Write one approval before its `submitted` acknowledgment is published."""
        now = iso_now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO inbound_tasks (
                    task_id, peer, context_id, kind, state, interrupt, text,
                    variables, message_id, round, seen_ids, result,
                    result_parts, question, files, approval_level,
                    signature_required, response_topic, correlation, request_id,
                    created_at, updated_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?
                )
                ON CONFLICT(task_id) DO UPDATE SET
                    peer=excluded.peer,
                    context_id=excluded.context_id,
                    kind=excluded.kind,
                    state=excluded.state,
                    interrupt=excluded.interrupt,
                    text=excluded.text,
                    variables=excluded.variables,
                    round=excluded.round,
                    seen_ids=excluded.seen_ids,
                    result=excluded.result,
                    result_parts=excluded.result_parts,
                    question=excluded.question,
                    files=excluded.files,
                    approval_level=excluded.approval_level,
                    signature_required=excluded.signature_required,
                    response_topic=excluded.response_topic,
                    correlation=excluded.correlation,
                    request_id=excluded.request_id,
                    updated_at=excluded.updated_at
                """,
                (
                    task.task_id,
                    task.peer,
                    task.context_id,
                    task.kind,
                    task.state,
                    task.interrupt,
                    text,
                    json.dumps(variables, ensure_ascii=True),
                    "",
                    task.round,
                    json.dumps(task.seen_ids, ensure_ascii=True),
                    task.result,
                    json.dumps(task.result_parts, ensure_ascii=True),
                    task.question,
                    json.dumps(task.files, ensure_ascii=True),
                    task.approval_level,
                    int(task.signature_required),
                    response_topic,
                    correlation,
                    request_id,
                    task.since or now,
                    now,
                ),
            )

    def update_inbound(self, task: InboundTask) -> None:
        """Mirror one transition of an approval already in the file."""
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE inbound_tasks SET
                    state=?, interrupt=?, round=?, seen_ids=?, result=?,
                    result_parts=?, question=?, files=?, approval_level=?,
                    signature_required=?, updated_at=?
                WHERE task_id=?
                """,
                (
                    task.state,
                    task.interrupt,
                    task.round,
                    json.dumps(task.seen_ids, ensure_ascii=True),
                    task.result,
                    json.dumps(task.result_parts, ensure_ascii=True),
                    task.question,
                    json.dumps(task.files, ensure_ascii=True),
                    task.approval_level,
                    int(task.signature_required),
                    iso_now(),
                    task.task_id,
                ),
            )

    def finish_inbound(self, task_id: str, state: str, result: str = "") -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE inbound_tasks SET state=?, result=?, updated_at=? "
                "WHERE task_id=?",
                (state, result, iso_now(), task_id),
            )

    def pending_approvals(self) -> list[InboundTask]:
        """Approvals received but not decided, oldest first."""
        placeholders = ",".join("?" for _ in TERMINAL_STATUSES)
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM inbound_tasks WHERE kind='approval' "
                f"AND state NOT IN ({placeholders}) ORDER BY created_at",
                tuple(TERMINAL_STATUSES),
            ).fetchall()
        found: list[InboundTask] = []
        for row in rows:
            raw = str(row["variables"] or "{}")
            try:
                variables = json.loads(raw)
            except json.JSONDecodeError:
                variables = {}
            info = (
                ApprovalInfo.from_variables(variables, str(row["peer"]))
                if isinstance(variables, dict)
                else None
            )
            try:
                seen = json.loads(str(row["seen_ids"] or "[]"))
            except json.JSONDecodeError:
                seen = []
            try:
                files = json.loads(str(row["files"] or "[]"))
            except json.JSONDecodeError:
                files = []
            try:
                result_parts = json.loads(str(row["result_parts"] or "[]"))
            except json.JSONDecodeError:
                result_parts = []
            found.append(
                InboundTask(
                    str(row["task_id"]),
                    str(row["peer"]),
                    str(row["created_at"]),
                    state=str(row["state"]),
                    interrupt=str(row["interrupt"]),
                    question=str(row["question"]),
                    result=str(row["result"]),
                    result_parts=(
                        list(result_parts) if isinstance(result_parts, list) else []
                    ),
                    files=list(files) if isinstance(files, list) else [],
                    context_id=str(row["context_id"]),
                    kind="approval",
                    approval=info,
                    round=int(row["round"]),
                    seen_ids=list(seen) if isinstance(seen, list) else [],
                    approval_level=str(row["approval_level"]),
                    signature_required=bool(row["signature_required"]),
                    response_topic=str(row["response_topic"]),
                    correlation=str(row["correlation"]),
                    request_id=str(row["request_id"]),
                )
            )
        return found

    # ── outbound ────────────────────────────────────────────────────────

    def record_outbound(
        self,
        task_id: str,
        peer: str,
        *,
        call_id: str,
        action_class: str,
        tool: str,
    ) -> None:
        now = iso_now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO outbound_approvals (
                    task_id, peer, call_id, action_class, tool, state, result,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'sent', '', ?, ?)
                """,
                (task_id, peer, call_id, action_class, tool, now, now),
            )

    def update_outbound(self, task_id: str, state: str, result: str = "") -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE outbound_approvals SET state=?, result=?, updated_at=? "
                "WHERE task_id=?",
                (state, result, iso_now(), task_id),
            )

    def outbound_approvals(self) -> list[OutboundApproval]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM outbound_approvals ORDER BY created_at"
            ).fetchall()
        return [
            OutboundApproval(
                task_id=str(row["task_id"]),
                peer=str(row["peer"]),
                call_id=str(row["call_id"]),
                action_class=str(row["action_class"]),
                tool=str(row["tool"]),
                state=str(row["state"]),
                result=str(row["result"]),
                since=str(row["created_at"]),
            )
            for row in rows
        ]

    def open_outbound_approvals(self) -> list[OutboundApproval]:
        """The outbound approvals still waiting for the peer's verdict.

        **A decided row is not a task.**  `peer_agent_task_list` read every row
        the file held, so an approval answered or refused an hour ago came back
        as an open `unknown` task for ever — the restore path is meant to let a
        model re-send or cancel something this process lost, not to resurrect a
        decision the peer already delivered.  `timed_out` stays open: the
        requester's wait ended, but the peer may still answer and the row is
        updated when it does.
        """
        return [
            one
            for one in self.outbound_approvals()
            if one.state in _OPEN_OUTBOUND_STATES
        ]

    def prune(self, ttl: float) -> None:
        """Drop decided approvals older than the task TTL."""
        days = ttl / 86400.0
        placeholders = ",".join("?" for _ in TERMINAL_STATUSES)
        with self._connect() as connection:
            connection.execute(
                f"DELETE FROM inbound_tasks WHERE kind='approval' "
                f"AND state IN ({placeholders}) "
                f"AND julianday('now') - julianday(updated_at) > ?",
                (*TERMINAL_STATUSES, days),
            )
            connection.execute(
                "DELETE FROM outbound_approvals WHERE state != 'sent' "
                "AND julianday('now') - julianday(updated_at) > ?",
                (days,),
            )
