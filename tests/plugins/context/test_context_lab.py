"""The context lab over the wire: named policy definitions and the rebuild trace."""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from slife2.lab.trace import read_events, trace_file
from slife2.libs.host.config import default_config
from slife2.libs.host.context_config import TraceSettings
from slife2.libs.turn.messages import Message
from slife2.libs.turn.policy import (
    DUAL_GRANULARITY,
    DualGranularityPolicy,
    MessagesSettings,
)
from slife2.libs.turn.tokens import estimate_turn_tokens
from slife2.plugins.context.server import build_server
from tests.fakes import StubEmbedder

pytestmark = pytest.mark.unit

EMBEDDER = StubEmbedder()
SYSTEM = {"role": "system", "content": "You are jack."}
TRACE = TraceSettings(enabled=True, path="runtime/context-trace")


def _exchange(question: str, answer: str) -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]


class Replies:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)

    async def __call__(
        self,
        agent: str,
        subagent: str,
        model: str,
        messages: list[Any],
        *,
        usage: str = "",
    ) -> str:
        return self.replies.pop(0)


def _shown_turn_ids(messages: list[dict[str, Any]]) -> list[int]:
    found: list[int] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, str):
            continue
        for match in re.finditer(r"\[TURN:(\{[^}]*\})", content):
            found.append(int(json.loads(match.group(1))["turn_id"]))
    return found


class Screen:
    """A recall screen that keeps every turn it is shown."""

    async def __call__(
        self,
        agent: str,
        subagent: str,
        model: str,
        messages: list[dict[str, Any]],
    ) -> str:
        return json.dumps({"keep": {"turn_ids": _shown_turn_ids(messages)}})


class RerankingEmbedder(StubEmbedder):
    """Stub embeddings plus a cross-encoder scoring a document by a marker."""

    rerank_model = "stub-rerank"

    async def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[tuple[int, float]] | None:
        return [
            (index, 1.0 if "high" in document else 0.1)
            for index, document in enumerate(documents)
        ]


@dataclass(frozen=True)
class NoRecallPolicy:
    """A plain policy object: renders whole turns but never buys a recall."""

    name: str = "no_recall"
    settings: MessagesSettings = field(default_factory=MessagesSettings)

    @property
    def kind(self) -> str:
        return "no_recall"

    def turn_cost(self, messages: Sequence[Mapping[str, Any]]) -> int:
        return estimate_turn_tokens(messages)

    def recall_budget(
        self, *, prompt_window: int, base_cost: int, ceiling: float
    ) -> int:
        return 0

    def fit(
        self,
        ranked: Sequence[int],
        costs: Mapping[int, int],
        budget: int,
        *,
        question: bool,
    ) -> list[int]:
        return []

    def render(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        head: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return DUAL_GRANULARITY.render(rows, head=head)

    def turn_message_id(self, turn_id: int, index: int) -> str:
        return DUAL_GRANULARITY.turn_message_id(turn_id, index)

    def live_id(self, messages: Sequence[Message], index: int) -> str:
        return DUAL_GRANULARITY.live_id(messages, index)

    def compact_schema(self) -> dict[str, Any]:
        return DUAL_GRANULARITY.compact_schema()

    def compact_view(
        self,
        messages: Sequence[Message],
        hidden: Collection[str],
        *,
        annotate_assistant: bool = False,
    ) -> list[Message]:
        return DUAL_GRANULARITY.compact_view(
            messages, hidden, annotate_assistant=annotate_assistant
        )

    def compact_selectable(self, view: Sequence[Message]) -> list[str]:
        return DUAL_GRANULARITY.compact_selectable(view)

    def compact_due(
        self,
        messages: Sequence[Message],
        hidden: Collection[str],
        *,
        last_tokens: int,
        prompt_window: int,
        compact_at: float,
        held: bool,
    ) -> tuple[list[Message], list[str]] | None:
        return DUAL_GRANULARITY.compact_due(
            messages,
            hidden,
            last_tokens=last_tokens,
            prompt_window=prompt_window,
            compact_at=compact_at,
            held=held,
        )

    def compact_unknown(
        self,
        selectable: Collection[str],
        ids: Collection[str],
        hidden: Collection[str] = (),
    ) -> list[str]:
        return DUAL_GRANULARITY.compact_unknown(selectable, ids, hidden)

    def compact_apply(
        self,
        view: Sequence[Message],
        hidden: Collection[str],
        ids: Sequence[str],
    ) -> tuple[list[str], list[list[str]]]:
        return DUAL_GRANULARITY.compact_apply(view, hidden, ids)

    def compact_usage(
        self,
        messages: Sequence[Message],
        hidden: Collection[str],
        prompt_window: int,
    ) -> str:
        return DUAL_GRANULARITY.compact_usage(messages, hidden, prompt_window)


@dataclass(frozen=True)
class MarkingPolicy(DualGranularityPolicy):
    """A whole-turn policy whose render adds one marker message."""

    name: str = "marking"

    def render(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        head: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return [
            *DUAL_GRANULARITY.render(rows, head=head),
            {"role": "assistant", "content": "MARK"},
        ]


def _config_with_window(window: int):
    config = default_config()
    provider = config.providers["deepseek"]
    shipped = provider.models["deepseek-flash"]
    return replace(
        config,
        providers={
            "deepseek": replace(
                provider,
                models={
                    "deepseek-flash": replace(
                        shipped, context_window=window, max_tokens=None
                    )
                },
            )
        },
    )


def _config(
    window: int = 1000,
    *,
    policies: Mapping[str, Any] | None = None,
    selected: str = "dual_granularity",
    trace: TraceSettings | None = None,
):
    definitions = (
        dict(policies)
        if policies is not None
        else {"dual_granularity": DUAL_GRANULARITY}
    )
    base = _config_with_window(window)
    surface = base.context_config.surfaces["messages.live_context"]
    return replace(
        base,
        context_config=replace(
            base.context_config,
            surfaces={
                **base.context_config.surfaces,
                "messages.live_context": replace(
                    surface, selected=selected, policies=definitions
                ),
            },
            trace=trace if trace is not None else TraceSettings(enabled=False),
        ),
    )


async def _seed(client: Client, agent: str, *exchanges: tuple[str, str]) -> list[int]:
    written: list[int] = []
    for question, answer in exchanges:
        stored = await client.call_tool(
            "remember", {"agent": agent, "messages": _exchange(question, answer)}
        )
        written.append(stored.data["turn_id"])
    return written


async def _rebuild(client: Client, **overrides: Any):
    return await client.call_tool(
        "rebuild",
        {
            "agent": "jack",
            "messages": [
                SYSTEM,
                {"role": "user", "content": "one"},
                {"role": "assistant", "content": "1"},
            ],
            "turn_ids": [1],
            **overrides,
        },
    )


def _trace_events(home: Path) -> list[dict[str, Any]]:
    return read_events(trace_file(home / "runtime" / "context-trace", "jack"))


@pytest.mark.asyncio
async def test_a_traced_rebuild_writes_one_event(isolated_runtime: Path) -> None:
    server = build_server(
        _config(trace=TRACE),
        embedder=EMBEDDER,
        ask=Replies('{"keep": {"turn_ids": [1]}, "recall": {"query": "trump"}}'),
        screen=Screen(),
    )
    async with Client(server) as client:
        await _seed(client, "jack", ("trump one", "1"), ("trump two", "2"))
        answer = await _rebuild(client)

    events = _trace_events(isolated_runtime)
    assert len(events) == 1
    event = events[0]
    assert event["v"] == 1
    assert isinstance(event["id"], str) and event["id"]
    assert event["slife2_version"]
    assert event["agent"] == "jack"
    assert event["policy"] == "dual_granularity"
    assert event["policy_kind"] == "dual_granularity"
    assert event["prompt_window"] == 1000
    assert event["decision"]["keep"] == [1]
    assert event["decision"]["recall"]["query"] == "trump"
    assert event["base"] == [1]
    assert event["in_hand"] == [1]
    recall = event["recall"]
    assert recall["status"] == "asked"
    assert recall["question"] is True
    assert recall["embedder"] == "stub:one"
    assert recall["rerank_model"] == ""
    assert recall["order"] == [2]
    assert recall["kept"] == [2]
    assert recall["costs"]["2"] > 0
    assert recall["budget"] == int(1000 * 0.8) - recall["base_cost"]
    assert event["pre_screen"] == [1, 2]
    assert event["final"] == [1, 2]
    assert event["changed"] is True
    assert event["rendered"]["tokens"] > 0
    assert [row["turn_id"] for row in event["rendered"]["turns"]] == [1, 2]
    assert answer.data["turn_ids"] == [1, 2]


@pytest.mark.asyncio
async def test_an_unchanged_rebuild_is_traced_as_an_in_hand_exit(
    isolated_runtime: Path,
) -> None:
    server = build_server(
        _config(trace=TRACE),
        embedder=EMBEDDER,
        ask=Replies('{"keep": {"turn_ids": [1]}, "recall": {}}'),
        screen=Screen(),
    )
    async with Client(server) as client:
        await _seed(client, "jack", ("trump one", "1"))
        answer = await _rebuild(client)

    assert answer.data["changed"] is False
    events = _trace_events(isolated_runtime)
    assert len(events) == 1
    event = events[0]
    assert event["changed"] is False
    assert event["reason"] == "asked"
    assert event["recall"] is None
    assert event["pre_screen"] == [1]
    assert event["final"] == [1]
    assert [row["turn_id"] for row in event["rendered"]["turns"]] == [1]


@pytest.mark.asyncio
async def test_no_trace_is_written_without_the_switch(isolated_runtime: Path) -> None:
    server = build_server(
        _config(),
        embedder=EMBEDDER,
        ask=Replies('{"keep": {"turn_ids": [1]}, "recall": {}}'),
    )
    async with Client(server) as client:
        await _seed(client, "jack", ("trump one", "1"))
        await _rebuild(client)
    assert not (isolated_runtime / "runtime" / "context-trace").exists()


@pytest.mark.asyncio
async def test_a_policy_definition_carries_its_own_parameters(
    isolated_runtime: Path,
) -> None:
    """A named definition with the whole-turn kind and a tight ceiling."""
    tight = DualGranularityPolicy(name="tight", settings=MessagesSettings(ceiling=0.01))
    server = build_server(
        _config(policies={"tight": tight}, selected="tight", trace=TRACE),
        embedder=EMBEDDER,
        ask=Replies('{"keep": {"turn_ids": [1]}, "recall": {"query": "trump"}}'),
        screen=Screen(),
    )
    async with Client(server) as client:
        await _seed(
            client,
            "jack",
            ("trump one", "1"),
            ("trump " + "word " * 30, "2"),
        )
        answer = await _rebuild(client)

    assert answer.data["over_budget"] == [2]
    events = _trace_events(isolated_runtime)
    assert events[0]["policy"] == "tight"
    assert events[0]["policy_kind"] == "dual_granularity"
    assert events[0]["settings"]["ceiling"] == 0.01
    assert (
        events[0]["recall"]["budget"]
        == int(1000 * 0.01) - events[0]["recall"]["base_cost"]
    )


@pytest.mark.asyncio
async def test_a_plain_policy_object_is_run_when_selected(
    isolated_runtime: Path,
) -> None:
    server = build_server(
        _config(
            policies={
                "dual_granularity": DUAL_GRANULARITY,
                "no_recall": NoRecallPolicy(),
            },
            selected="no_recall",
            trace=TRACE,
        ),
        embedder=EMBEDDER,
        ask=Replies('{"keep": {"turn_ids": [1]}, "recall": {"query": "trump"}}'),
        screen=Screen(),
    )
    async with Client(server) as client:
        await _seed(client, "jack", ("trump one", "1"), ("trump two", "2"))
        answer = await _rebuild(client)
    assert answer.data["headroom"] == "none"
    events = _trace_events(isolated_runtime)
    assert events[0]["policy"] == "no_recall"
    assert events[0]["policy_kind"] == "no_recall"


@pytest.mark.asyncio
async def test_restore_renders_through_the_selected_policy(
    isolated_runtime: Path,
) -> None:
    server = build_server(
        _config(policies={"marking": MarkingPolicy()}, selected="marking"),
        embedder=EMBEDDER,
    )
    async with Client(server) as client:
        await _seed(client, "jack", ("trump one", "1"))
        restored = await client.call_tool(
            "restore", {"agent": "jack", "messages": [SYSTEM]}
        )
    assert restored.data["messages"][-1] == {"role": "assistant", "content": "MARK"}


@pytest.mark.asyncio
async def test_an_unknown_selection_fails_the_rebuild() -> None:
    server = build_server(
        _config(selected="nope"),
        embedder=EMBEDDER,
        ask=Replies('{"keep": {"turn_ids": [1]}, "recall": {}}'),
    )
    async with Client(server) as client:
        await _seed(client, "jack", ("trump one", "1"))
        with pytest.raises(ToolError, match="not a defined policy"):
            await _rebuild(client)


@pytest.mark.asyncio
async def test_the_reranker_scores_are_recorded(isolated_runtime: Path) -> None:
    server = build_server(
        _config(trace=TRACE),
        embedder=RerankingEmbedder(),
        ask=Replies('{"keep": {"turn_ids": [1]}, "recall": {"query": "trump high"}}'),
        screen=Screen(),
    )
    async with Client(server) as client:
        await _seed(
            client,
            "jack",
            ("trump one", "1"),
            ("trump two", "2"),
            ("high trump three", "3"),
        )
        await _rebuild(client)
    recall = _trace_events(isolated_runtime)[0]["recall"]
    assert recall["rerank"] == ""
    assert recall["embedder"] == "stub:one"
    assert recall["rerank_model"] == "stub-rerank"
    assert dict(recall["reranked"]) == {2: 0.1, 3: 1.0}
    assert set(recall["gated"]) == {2, 3}
    assert recall["order"] == [3]
