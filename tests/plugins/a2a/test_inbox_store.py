"""The durable approval inbox: round-trip, refusal, and the scanner."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from slife2.libs.host.paths import a2a_inbox_db, a2a_inbox_dbs
from slife2.libs.store.db import StaleSchema
from slife2.plugins.a2a.approval import ApprovalInfo
from slife2.plugins.a2a.inbound_store import InboundTask, iso_now
from slife2.plugins.a2a.inbox_store import InboxStore

pytestmark = pytest.mark.unit


def a_record(task_id: str = "t1") -> InboundTask:
    info = ApprovalInfo(
        requester="jill",
        action_class="payment",
        tool="pay",
        call_id="c1",
        arguments_text='{"amount": 10}',
    )
    return InboundTask(
        task_id,
        "jill",
        iso_now(),
        kind="approval",
        approval=info,
        context_id="ctx-1",
        response_topic="a2a/v1/reply/acme/ops/jack/s1",
        correlation="corr-1",
        request_id="rpc-1",
    )


def test_an_approval_round_trips_and_finishes(tmp_path: Path) -> None:
    store = InboxStore.open(tmp_path / "a2a-inbox.db", agent="jack")
    record = a_record()
    assert record.approval is not None

    store.record_inbound(
        record,
        response_topic=record.response_topic,
        correlation=record.correlation,
        request_id=record.request_id,
        text="please approve",
        variables=record.approval.to_variables(),
    )

    pending = store.pending_approvals()
    assert len(pending) == 1
    restored = pending[0]
    assert restored.kind == "approval"
    assert restored.approval is not None
    assert restored.approval.action_class == "payment"
    assert restored.approval.tool == "pay"
    assert restored.response_topic == record.response_topic
    assert restored.correlation == record.correlation
    assert restored.request_id == record.request_id

    restored.approval_level = "human"
    restored.signature_required = True
    store.update_inbound(restored)
    assert store.pending_approvals()[0].signature_required

    store.finish_inbound("t1", "completed", "signed")
    assert store.pending_approvals() == []


def test_an_outbound_approval_is_the_requesters_record(tmp_path: Path) -> None:
    store = InboxStore.open(tmp_path / "a2a-inbox.db", agent="jack")

    store.record_outbound(
        "t1", "jill", call_id="c1", action_class="payment", tool="pay"
    )
    rows = store.outbound_approvals()
    assert len(rows) == 1
    assert (rows[0].peer, rows[0].state, rows[0].tool) == ("jill", "sent", "pay")

    store.update_outbound("t1", "answered", "ok")
    assert store.outbound_approvals()[0].state == "answered"


def test_files_and_result_parts_round_trip(tmp_path: Path) -> None:
    """A re-offered approval still names the file the requester sent."""
    store = InboxStore.open(tmp_path / "a2a-inbox.db", agent="jack")
    record = a_record()
    assert record.approval is not None
    record.files = [
        {
            "name": "receipt.pdf",
            "media_type": "application/pdf",
            "size": 10,
            "path": "agents/jack/a2a-files/x/receipt.pdf",
        }
    ]
    store.record_inbound(
        record,
        response_topic=record.response_topic,
        correlation=record.correlation,
        request_id=record.request_id,
        text="please approve",
        variables=record.approval.to_variables(),
    )

    restored = store.pending_approvals()[0]
    assert restored.files == record.files

    restored.result_parts = [{"text": "the answer"}]
    store.update_inbound(restored)
    assert store.pending_approvals()[0].result_parts == [{"text": "the answer"}]


def test_a_file_with_an_older_table_is_refused_by_name(tmp_path: Path) -> None:
    """**Damage is not an empty inbox.**  The file is named, not read as none."""
    path = tmp_path / "a2a-inbox.db"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE inbound_tasks (task_id TEXT PRIMARY KEY)")
    connection.commit()
    connection.close()

    with pytest.raises(StaleSchema, match="predates this build"):
        InboxStore.open(path, agent="jack")


def test_open_tasks_names_a_restored_outbound_approval(tmp_path: Path) -> None:
    """A requester that restarted sees what it asked, and does not pretend it
    knows the answer."""
    from slife2.libs.host.config import A2ASettings
    from slife2.plugins.a2a.mesh import A2AMesh

    store = InboxStore.open(tmp_path / "a2a-inbox.db", agent="jack")
    store.record_outbound(
        "t1", "jill", call_id="c1", action_class="payment", tool="pay"
    )
    mesh = A2AMesh(A2ASettings(configured=True), "jack", durable=store)

    row = next(row for row in mesh.open_tasks() if row["task_id"] == "t1")

    assert row["direction"] == "sent"
    assert row["status"] == "unknown"
    assert row["kind"] == "approval"
    assert row["member"] == "jill"


def test_the_scanner_finds_an_agents_inbox_in_its_home(
    isolated_runtime: Path,
) -> None:
    path = a2a_inbox_db("jack")
    InboxStore.open(path, agent="jack")

    found = a2a_inbox_dbs()

    assert [(ledger.home.resolve(), ledger.path.name) for ledger in found] == [
        (isolated_runtime.resolve(), "a2a-inbox.db")
    ]


def test_a_decided_outbound_approval_is_not_an_open_task(tmp_path: Path) -> None:
    """**The restore list is open work, not a graveyard.**

    `peer_agent_task_list` read every row in the file, so an approval answered
    or refused long ago came back as an `unknown` task for the life of the
    member (and after every restart).  Only `sent` and `timed_out` still await
    the peer's verdict.
    """
    from slife2.libs.host.config import A2ASettings
    from slife2.plugins.a2a.mesh import A2AMesh

    store = InboxStore.open(tmp_path / "a2a-inbox.db", agent="jack")
    for task_id, state in (
        ("s", "sent"),
        ("t", "timed_out"),
        ("a", "answered"),
        ("r", "refused"),
        ("f", "failed"),
    ):
        store.record_outbound(
            task_id, "jill", call_id=f"c-{task_id}", action_class="payment", tool="pay"
        )
        if state != "sent":
            store.update_outbound(task_id, state)
    mesh = A2AMesh(A2ASettings(configured=True), "jack", durable=store)

    open_ids = {row["task_id"] for row in mesh.open_tasks()}

    assert open_ids == {"s", "t"}
