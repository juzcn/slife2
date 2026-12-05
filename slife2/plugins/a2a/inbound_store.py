"""In-memory record of the inbound A2A tasks one mesh is holding.

**A task's state lives here, not in a coroutine.**  One round is one
``SendMessage``; the responder runs a short-lived handler for it and then lets
go.  An interrupted task (``input-required``/``auth-required``) has no handler
at all: the profile lets the peer continue it later with the same ``Task.id``
and ``context_id``, and this table is what remembers the question and the
round in between.  The table is also the single answer to "what is this task
now" — the responder, ``task_list`` and the dedup path all read it.

Lifetime:

- ``working`` — a round is live.  A dropped connection kills the round and the
  record: the model's bridge died with it.  The requester does not re-send — its
  ladder stopped at the responder's ``submitted`` acknowledgement — so the work
  is lost and its own task row is left for that peer to notice, cancel, or
  report as never answered.
- ``interrupted`` / terminal — kept for process life.  A reconnect keeps them,
  so a continuation or a retry can still be answered.  A **restart** starts
  empty: the bridge and the reply topic are process-local, exactly as before,
  and the profile does not require durable task state.  A peer that is still
  waiting is visible on its own side, where it can cancel or re-send.
- Terminal records are kept for the dedup TTL (not reported as open), then
  pruned.  The cap is terminal-first, so interrupted work is the last thing
  evicted.

Nothing here touches the disk.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from slife2.libs.host.config import APPROVAL_HUMAN
from slife2.plugins.a2a.capacity import prune_to_cap
from slife2.plugins.a2a.states import INTERRUPTED, TERMINAL_STATUSES, WORKING

if TYPE_CHECKING:
    from slife2.plugins.a2a.approval import ApprovalInfo

#: One mesh's inbound table is bounded; terminal records go first.
MAX_INBOUND = 500

#: How many message ids/texts a task remembers for retry detection.  A retry
#: reuses one of these; the cap keeps a long-lived interrupted task small.
_MAX_SEEN = 32

logger = logging.getLogger(__name__)


def iso_now() -> str:
    """Current UTC time as an ISO-8601 string (official A2A timestamps).

    Public because it is a **shape** and not this store's clock: a task's row
    says when it started wherever it is reported from, and two spellings of the
    same timestamp in one answer would be the reader's problem to reconcile
    (`slife2.plugins.a2a.mesh`'s outgoing sends stamp themselves with this too).
    """
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


@dataclass
class InboundTask:
    """One inbound A2A task, and the state that survives between rounds."""

    task_id: str
    peer: str
    """Sending peer's agent name."""

    since: str
    """ISO-8601 UTC arrival time."""

    state: str = WORKING
    """``working``, ``interrupted``, or one of `TERMINAL_STATUSES`."""

    interrupt: str = ""
    """``input_required`` / ``auth_required`` while interrupted, else ``""``."""

    question: str = ""
    """What the peer asked for while interrupted."""

    result: str = ""
    """The terminal artifact/reason."""

    context_id: str = ""
    """The conversation this task belongs to (the profile's continuation key)."""

    kind: str = "task"
    """``task``, the private ``message`` shape, or ``approval``."""

    approval: ApprovalInfo | None = None
    """The approval this task is, when its variables said so."""

    approval_level: str = ""
    """The approver's resolved level (``machine`` / ``human``), set by the
    writer under the approver's home before the task becomes a turn."""

    signature_required: bool = False
    """True for a ``human`` class: the model may not settle it; a person signs."""

    #: The request's reply properties, kept so a decision reached after a
    #: restart can publish its terminal on the topic the requester is on.
    response_topic: str = ""
    correlation: str = ""
    request_id: str = ""

    round: int = 1
    """Which ``SendMessage`` this task is on (1 for the first)."""

    seen_ids: list[str] = field(default_factory=list)
    updated: float = field(default_factory=time.monotonic)

    files: list[dict[str, Any]] = field(default_factory=list)
    """The files this task's latest round carried, as ``ReceivedFile.record``
    mappings: name, media type, size and the path relative to this member's
    home.  An approval keeps them in its durable row so a re-offer can name the
    same files to the person who signs."""

    result_parts: list[dict[str, Any]] = field(default_factory=list)
    """The file parts a completed round published with its artifact, kept for
    the dedup replay a retrying peer asks for."""

    def seen(self, message_id: str) -> bool:
        """Whether this message id has already been accepted for this task."""
        return bool(message_id) and message_id in self.seen_ids

    def remember(self, message_id: str) -> None:
        """Record one accepted message for retry detection."""
        if message_id and message_id not in self.seen_ids:
            self.seen_ids.append(message_id)
            del self.seen_ids[:-_MAX_SEEN]


class InboundStore:
    """The inbound tasks one mesh is holding, keyed by ``Task.id``."""

    def __init__(self, durable: Any | None = None) -> None:
        self._tasks: dict[str, InboundTask] = {}
        #: The approval inbox this table mirrors, when the mesh has one.  Only
        #: approvals are written through: their wait may outlive the process,
        #: while an ordinary task's bridge dies with it.
        self._durable = durable

    def _persist(self, task: InboundTask) -> None:
        """Mirror one approval transition, reporting rather than raising.

        **The initial record is the writer's to fail on** (`MeshResponder._round`
        persists before the `submitted` ack).  A later transition that cannot be
        written is logged: the in-memory state is the live answer, and the file
        is the durability mirror — losing a later update is a stale mirror, not
        a wrong task.
        """
        if self._durable is None or task.kind != "approval":
            return
        try:
            self._durable.update_inbound(task)
        except Exception:  # noqa: BLE001 - the live record is the answer here
            logger.exception("a2a_inbox_update_failed task=%s", task.task_id)

    # ── Lifecycle ───────────────────────────────────────────────────────

    def add(
        self,
        task_id: str,
        peer: str,
        *,
        context_id: str = "",
        kind: str = "task",
        message_id: str = "",
    ) -> InboundTask:
        """A task just arrived — this process now holds its bridge."""
        if not task_id:
            return InboundTask("", peer, iso_now())
        task = self._tasks.get(task_id)
        if task is None:
            task = InboundTask(
                task_id,
                peer,
                iso_now(),
                context_id=context_id,
                kind=kind,
            )
            self._tasks[task_id] = task
        elif context_id and not task.context_id:
            task.context_id = context_id
        task.remember(message_id)
        task.updated = time.monotonic()
        return task

    def mark_approval(self, task_id: str, approval: ApprovalInfo) -> None:
        """Mark one task as an approval, before it reaches the writer."""
        task = self._tasks.get(task_id)
        if task is None:
            return
        task.kind = "approval"
        task.approval = approval
        task.updated = time.monotonic()

    def set_approval_level(self, task_id: str, level: str) -> None:
        """Record the approver's level for one approval, under its home."""
        task = self._tasks.get(task_id)
        if task is None:
            return
        task.approval_level = level
        task.signature_required = level == APPROVAL_HUMAN
        task.updated = time.monotonic()
        self._persist(task)

    def begin_round(self, task_id: str, message_id: str) -> bool:
        """Resume an interrupted task on a continuation's new round."""
        task = self._tasks.get(task_id)
        if task is None or task.state != INTERRUPTED:
            return False
        task.state = WORKING
        task.interrupt = ""
        task.question = ""
        task.round += 1
        task.remember(message_id)
        task.updated = time.monotonic()
        self._persist(task)
        return True

    def interrupt(self, task_id: str, interrupt: str, question: str) -> None:
        """The round ended waiting for the peer; no terminal is published."""
        task = self._tasks.get(task_id)
        if task is None or task.state in TERMINAL_STATUSES:
            return
        task.state = INTERRUPTED
        task.interrupt = interrupt
        task.question = question or ""
        task.updated = time.monotonic()
        self._persist(task)

    def terminal(
        self,
        task_id: str,
        state: str,
        result: str = "",
        *,
        result_parts: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        """The task ended; the record stays for dedup until the TTL."""
        task = self._tasks.get(task_id)
        if task is None:
            return
        task.state = state
        task.interrupt = ""
        task.question = ""
        task.result = result or ""
        task.result_parts = [dict(part) for part in result_parts]
        task.updated = time.monotonic()
        self._persist(task)

    def drop(self, task_id: str) -> None:
        """Forget one task (used by tests and by a forced cleanup)."""
        self._tasks.pop(task_id, None)

    def forget_working(self) -> None:
        """A connection ended: every live round's bridge died with it.

        Interrupted and terminal records stay.  An interrupted task has no
        coroutine to lose, and a terminal one is what a retry replays.
        """
        for task_id, task in list(self._tasks.items()):
            # **An approval's bridge is the durable inbox, not this round.**
            # Its request was received, and the next join re-offers it; dropping
            # it here is what lost a signature on a reconnect.
            if task.state == WORKING and task.kind != "approval":
                self._tasks.pop(task_id, None)

    def get(self, task_id: str) -> InboundTask | None:
        return self._tasks.get(task_id)

    # ── Read ────────────────────────────────────────────────────────────

    def pending(self) -> list[InboundTask]:
        """Tasks still open — a round is live, or the peer is waiting on us."""
        rows = [
            task
            for task in self._tasks.values()
            if task.state in (WORKING, INTERRUPTED)
        ]
        return sorted(rows, key=lambda t: t.since or "")

    # ── Maintenance ─────────────────────────────────────────────────────

    def prune(self, ttl: float) -> None:
        """Drop old terminal records, then the oldest of anything over the cap."""
        now = time.monotonic()
        for task_id in [
            k
            for k, v in self._tasks.items()
            if v.state in TERMINAL_STATUSES and now - v.updated > ttl
        ]:
            self._tasks.pop(task_id, None)
        # **Terminal first, then live work, and a paused task last** — the one
        # order, in `capacity.prune_to_cap`, shared with the outbound store.
        prune_to_cap(
            self._tasks,
            MAX_INBOUND,
            key=lambda task: task.task_id,
            status=lambda task: task.state,
            age=lambda task: task.updated,
        )
