"""The development lab over the wire: `context.yaml`, the policy seam, the trace."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from slife2.lab.trace import read_events, trace_file
from slife2.libs.host.config import default_config
from slife2.libs.turn.policy import POLICIES, WHOLE_TURN
from slife2.libs.turn.tokens import estimate_turn_tokens
from slife2.plugins.context.server import build_server
from tests.fakes import StubEmbedder

pytestmark = pytest.mark.unit

EMBEDDER = StubEmbedder()
SYSTEM = {"role": "system", "content": "You are jack."}

LAB_CONFIG = """\
version: 1
context:
  policy: whole_turn
  ceiling: 0.8
  recall_page_limit: 80
  min_similarity: 0.52
  keyword_weight: 1.0
  rerank_min_score: 0.3
trace:
  enabled: true
  path: runtime/context-trace
eval:
  policies: [whole_turn]
  out: runtime/eval-report.json
"""


def _checkout(home: Path, text: str = LAB_CONFIG) -> Path:
    (home / "pyproject.toml").write_text(
        '[project]\nname = "slife2"\n', encoding="utf-8"
    )
    (home / "context.yaml").write_text(text, encoding="utf-8")
    return home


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

    async def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[tuple[int, float]] | None:
        return [
            (index, 1.0 if "high" in document else 0.1)
            for index, document in enumerate(documents)
        ]


@dataclass(frozen=True)
class NoRecallPolicy:
    """A research policy: it renders whole turns but never buys a recall."""

    name: str = "no_recall"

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
        return WHOLE_TURN.render(rows, head=head)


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


@pytest.mark.asyncio
async def test_a_checkout_rebuild_writes_one_trace_event(
    isolated_runtime: Path,
) -> None:
    home = _checkout(isolated_runtime)
    server = build_server(
        _config_with_window(1000),
        embedder=EMBEDDER,
        ask=Replies('{"keep": {"turn_ids": [1]}, "recall": {"query": "trump"}}'),
        screen=Screen(),
    )
    async with Client(server) as client:
        await _seed(client, "jack", ("trump one", "1"), ("trump two", "2"))
        answer = await _rebuild(client)

    events = read_events(trace_file(home / "runtime" / "context-trace", "jack"))
    assert len(events) == 1
    event = events[0]
    assert event["v"] == 1
    assert event["agent"] == "jack"
    assert event["policy"] == "whole_turn"
    assert event["prompt_window"] == 1000
    assert event["decision"]["keep"] == [1]
    assert event["decision"]["recall"]["query"] == "trump"
    assert event["base"] == [1]
    assert event["in_hand"] == [1]
    recall = event["recall"]
    assert recall["status"] == "asked"
    assert recall["question"] is True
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
    home = _checkout(isolated_runtime)
    server = build_server(
        _config_with_window(1000),
        embedder=EMBEDDER,
        ask=Replies('{"keep": {"turn_ids": [1]}, "recall": {}}'),
        screen=Screen(),
    )
    async with Client(server) as client:
        await _seed(client, "jack", ("trump one", "1"))
        answer = await _rebuild(client)

    assert answer.data["changed"] is False
    events = read_events(trace_file(home / "runtime" / "context-trace", "jack"))
    assert len(events) == 1
    event = events[0]
    assert event["changed"] is False
    assert event["reason"] == "asked"
    assert event["recall"] is None
    assert event["pre_screen"] == [1]
    assert event["final"] == [1]
    assert [row["turn_id"] for row in event["rendered"]["turns"]] == [1]


@pytest.mark.asyncio
async def test_context_yaml_settings_replace_the_homes_context(
    isolated_runtime: Path,
) -> None:
    """A tight ceiling from the lab file is the ceiling the rebuild spends."""
    home = _checkout(
        isolated_runtime, LAB_CONFIG.replace("ceiling: 0.8", "ceiling: 0.01")
    )
    server = build_server(
        _config_with_window(1000),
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
    events = read_events(trace_file(home / "runtime" / "context-trace", "jack"))
    assert events[0]["settings"]["ceiling"] == 0.01
    assert (
        events[0]["recall"]["budget"]
        == int(1000 * 0.01) - events[0]["recall"]["base_cost"]
    )


@pytest.mark.asyncio
async def test_the_selected_policy_is_resolved_from_slife2_yaml() -> None:
    """Production ships the policy its `context.policy` selects."""
    config = replace(
        _config_with_window(1000),
        context=replace(default_config().context, policy="no_recall"),
    )
    saved = POLICIES.get("no_recall")
    POLICIES["no_recall"] = NoRecallPolicy()
    try:
        server = build_server(
            config,
            embedder=EMBEDDER,
            ask=Replies('{"keep": {"turn_ids": [1]}, "recall": {"query": "trump"}}'),
            screen=Screen(),
        )
        async with Client(server) as client:
            await _seed(client, "jack", ("trump one", "1"), ("trump two", "2"))
            answer = await _rebuild(client)
    finally:
        if saved is None:
            POLICIES.pop("no_recall", None)
        else:
            POLICIES["no_recall"] = saved
    assert answer.data["headroom"] == "none"


@pytest.mark.asyncio
async def test_a_checkout_context_yaml_selects_a_research_policy(
    isolated_runtime: Path,
) -> None:
    home = _checkout(
        isolated_runtime, LAB_CONFIG.replace("policy: whole_turn", "policy: no_recall")
    )
    POLICIES["no_recall"] = NoRecallPolicy()
    try:
        server = build_server(
            _config_with_window(1000),
            embedder=EMBEDDER,
            ask=Replies('{"keep": {"turn_ids": [1]}, "recall": {"query": "trump"}}'),
            screen=Screen(),
        )
        async with Client(server) as client:
            await _seed(client, "jack", ("trump one", "1"), ("trump two", "2"))
            answer = await _rebuild(client)
    finally:
        POLICIES.pop("no_recall", None)
    assert answer.data["headroom"] == "none"
    events = read_events(trace_file(home / "runtime" / "context-trace", "jack"))
    assert events[0]["policy"] == "no_recall"


@pytest.mark.asyncio
async def test_an_unknown_policy_is_refused_naming_the_known_ones() -> None:
    config = replace(
        _config_with_window(1000),
        context=replace(default_config().context, policy="nope"),
    )
    server = build_server(
        config,
        embedder=EMBEDDER,
        ask=Replies('{"keep": {"turn_ids": [1]}, "recall": {}}'),
    )
    async with Client(server) as client:
        await _seed(client, "jack", ("trump one", "1"))
        with pytest.raises(ToolError, match="unknown policy 'nope'"):
            await _rebuild(client)


@pytest.mark.asyncio
async def test_a_non_checkout_home_writes_no_trace_even_with_a_stray_file(
    isolated_runtime: Path,
) -> None:
    """The gate is the caller's home: a production home is never asked."""
    (isolated_runtime / "context.yaml").write_text("not: [valid\n", encoding="utf-8")
    server = build_server(
        _config_with_window(1000),
        embedder=EMBEDDER,
        ask=Replies('{"keep": {"turn_ids": [1]}, "recall": {}}'),
    )
    async with Client(server) as client:
        await _seed(client, "jack", ("trump one", "1"))
        answer = await _rebuild(client)
    assert answer.data["turn_ids"] == [1]
    assert not (isolated_runtime / "runtime" / "context-trace").exists()


@pytest.mark.asyncio
async def test_tracing_can_be_switched_off_in_a_checkout(
    isolated_runtime: Path,
) -> None:
    home = _checkout(
        isolated_runtime, LAB_CONFIG.replace("enabled: true", "enabled: false")
    )
    server = build_server(
        _config_with_window(1000),
        embedder=EMBEDDER,
        ask=Replies('{"keep": {"turn_ids": [1]}, "recall": {}}'),
    )
    async with Client(server) as client:
        await _seed(client, "jack", ("trump one", "1"))
        await _rebuild(client)
    assert not (home / "runtime" / "context-trace").exists()


@pytest.mark.asyncio
async def test_the_reranker_scores_are_recorded(isolated_runtime: Path) -> None:
    home = _checkout(isolated_runtime)
    server = build_server(
        _config_with_window(1000),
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
    events = read_events(trace_file(home / "runtime" / "context-trace", "jack"))
    recall = events[0]["recall"]
    assert recall["rerank"] == ""
    assert dict(recall["reranked"]) == {2: 0.1, 3: 1.0}
    assert set(recall["gated"]) == {2, 3}
    assert recall["order"] == [3]
