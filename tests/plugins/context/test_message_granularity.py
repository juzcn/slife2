"""The message_granularity kind through the context plugin and the real turn.

The store-side pipeline (`rebuild`, `restore`, `trim`) is driven over the
in-memory transport with the decision seams scripted; the agent turn at the end
runs the real servers — context plugin, agent server, toolhub — over a home
whose selected policy is `message_granularity`, including the dead-end
regression: one stored turn larger than the prompt window is reduced by
message-level keep and the turn runs.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from typing import Any

import pytest
from fastmcp import Client

from slife2.libs.host.config import (
    DEFAULT_AGENT,
    ToolServerSettings,
    default_config,
)
from slife2.libs.host.paths import DATA_ENV_VAR, agent_dir
from slife2.libs.live_context.kinds.message_granularity import MESSAGE_GRANULARITY
from slife2.libs.live_context.kinds.message_granularity.document import (
    CURRENT_PREFIX,
)
from slife2.libs.store.db import TurnStore
from slife2.libs.turn.events import ViewCompacted, decode
from slife2.libs.turn.messages import StreamChatResult, ToolCall
from slife2.libs.turn.tokens import (
    estimate_text_tokens,
    estimate_turn_tokens,
)
from slife2.plugins.agent.server import build_server as build_agent
from slife2.plugins.context.server import build_server as build_context
from slife2.plugins.toolhub.server import build_server as build_hub
from tests.fakes import (
    FakeBackend,
    ScriptedTurn,
    StubEmbedder,
    a_home,
    plugin_transports,
    upstream_server,
    wait_until_settled,
    with_tool_load,
)

pytestmark = pytest.mark.unit

EMBEDDER = StubEmbedder()
SYSTEM = {"role": "system", "content": "You are jack."}


def _exchange(question: str, answer: str) -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]


def _mid(mid: str, role: str, content: Any, **extra: Any) -> dict[str, Any]:
    return {"_mid": mid, "role": role, "content": content, **extra}


def _config(*, window: int = 4000, **changes: Any):
    """The default config with message_granularity selected at *window* tokens."""
    base = default_config()
    provider = base.providers["deepseek"]
    shipped = provider.models["deepseek-flash"]
    config = replace(
        base,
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
    settings = replace(MESSAGE_GRANULARITY.settings, **changes)
    policy = replace(MESSAGE_GRANULARITY, settings=settings)
    surface = config.context_config.surfaces["messages.live_context"]
    config = replace(
        config,
        context_config=replace(
            config.context_config,
            surfaces={
                **config.context_config.surfaces,
                "messages.live_context": replace(
                    surface,
                    selected=policy.name,
                    policies={**surface.policies, policy.name: policy},
                ),
            },
        ),
    )
    load = config.tool_load_policy
    base_names = [
        name
        for name in load.settings.autoload
        if name not in ("_context_rebuild", "_context_compact")
    ]
    autoload = tuple(dict.fromkeys([*base_names, *policy.required_tools()]))
    return with_tool_load(config, autoload=autoload)


class Replies:
    """An `ask`/`screen` seam answering a scripted keep-list per page."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.asked: list[list[dict[str, Any]]] = []

    async def __call__(
        self,
        agent: str,
        subagent: str,
        model: str,
        messages: list[Any],
        *,
        usage: str = "",
    ) -> str:
        self.asked.append(messages)
        return self.replies.pop(0) if self.replies else json.dumps({"keep": []})


class Selector(Replies):
    """The trim seam: same script, `selectable` in the signature."""

    async def __call__(  # type: ignore[override]
        self,
        agent: str,
        subagent: str,
        model: str,
        messages: list[Any],
        selectable: list[str],
        *,
        usage: str = "",
    ) -> str:
        return await super().__call__(agent, subagent, model, messages, usage=usage)


class Screen(Replies):
    """The recall screen seam."""


class RankedEmbedder(StubEmbedder):
    """A reranker whose score follows a marker word in the recalled turn."""

    rerank_model = "stub-rerank"

    async def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[tuple[int, float]] | None:
        scored = [
            (
                index,
                1.0
                if "top" in document
                else 0.7
                if "second" in document
                else 0.1,
            )
            for index, document in enumerate(documents)
        ]
        return sorted(scored, key=lambda item: item[1], reverse=True)


class ScreenKeeper:
    """A recall screen that keeps every row it is shown and records each page."""

    def __init__(self) -> None:
        self.asked: list[list[dict[str, Any]]] = []

    async def __call__(
        self,
        agent: str,
        subagent: str,
        model: str,
        messages: list[Any],
    ) -> str:
        self.asked.append(messages)
        document = messages[-1]["content"]
        ids = [
            json.loads(line)["id"]
            for line in document.splitlines()
            if line.startswith('{"id"')
        ]
        return json.dumps({"keep": ids})


def _shown_ids(document: str) -> list[str]:
    return [
        json.loads(line)["id"]
        for line in document.splitlines()
        if line.startswith('{"id"')
    ]


async def _seed(client: Client, agent: str, *exchanges: tuple[str, str]) -> list[int]:
    written: list[int] = []
    for question, answer in exchanges:
        stored = await client.call_tool(
            "remember", {"agent": agent, "messages": _exchange(question, answer)}
        )
        written.append(stored.data["turn_id"])
    return written


# ── restore, save and the kind stamp ─────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_saved_turn_joins_the_message_keep_list_and_restores() -> None:
    """Saving appends `T.0..T.k` to the state; restore renders exactly those."""
    async with Client(build_context(_config(), embedder=EMBEDDER)) as client:
        ids = await _seed(client, "jack", ("first", "one"), ("second", "two"))
        store = TurnStore(agent_dir("jack") / "turns.db")
        stored = store.context()
        assert stored == {
            "kind": "message_granularity",
            "state": {
                "kept": [
                    f"{ids[0]}.0",
                    f"{ids[0]}.1",
                    f"{ids[1]}.0",
                    f"{ids[1]}.1",
                ]
            },
        }
        answer = await client.call_tool(
            "restore", {"agent": "jack", "messages": [SYSTEM]}
        )
    data = answer.data
    assert data["state"] == stored
    user_texts = [m["content"] for m in data["messages"] if m["role"] == "user"]
    assert user_texts[0].startswith("first") and "[TURN:" in user_texts[0]
    assert [m["_mid"] for m in data["messages"][1:]] == [
        f"{ids[0]}.0",
        f"{ids[0]}.1",
        f"{ids[1]}.0",
        f"{ids[1]}.1",
    ]
    assert [row["turn_id"] for row in data["turns"]] == ids


@pytest.mark.asyncio
async def test_a_restore_reads_a_dual_state_as_its_kept_messages() -> None:
    """Switching policy keeps the conversation: dual turn ids restore as messages."""
    async with Client(build_context(_config(), embedder=EMBEDDER)) as client:
        await _seed(client, "jack", ("one", "1"))
    store = TurnStore(agent_dir("jack") / "turns.db")
    store.set_context({"kind": "dual_granularity", "state": {"turn_ids": [1]}})

    async with Client(build_context(_config(), embedder=EMBEDDER)) as client:
        answer = await client.call_tool(
            "restore", {"agent": "jack", "messages": [SYSTEM]}
        )
    data = answer.data
    assert [m["_mid"] for m in data["messages"][1:]] == ["1.0", "1.1"]
    assert data["state"] == {
        "kind": "message_granularity",
        "state": {"kept": ["1.0", "1.1"]},
    }


@pytest.mark.asyncio
async def test_a_remember_reads_a_dual_state_as_whole_turns() -> None:
    """Saving a turn after a policy switch keeps the old whole turns and adds it."""
    async with Client(build_context(_config(), embedder=EMBEDDER)) as client:
        await _seed(client, "jack", ("one", "1"))
    store = TurnStore(agent_dir("jack") / "turns.db")
    store.set_context({"kind": "dual_granularity", "state": {"turn_ids": [1]}})
    async with Client(build_context(_config(), embedder=EMBEDDER)) as client:
        await client.call_tool(
            "remember", {"agent": "jack", "messages": _exchange("two", "2")}
        )
        answer = await client.call_tool(
            "restore", {"agent": "jack", "messages": [SYSTEM]}
        )
    assert store.context() == {
        "kind": "message_granularity",
        "state": {"turn_ids": [1, 2]},
    }
    assert [m["_mid"] for m in answer.data["messages"][1:]] == [
        "1.0",
        "1.1",
        "2.0",
        "2.1",
    ]


# ── the rebuild pipeline ─────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_rebuild_keeps_the_message_keep_list_and_drops_the_rest() -> None:
    ask = Replies('{"keep": ["2.0", "2.1", "cur.0"], "recall": {}}')
    async with Client(
        build_context(_config(), embedder=EMBEDDER, ask=ask, screen=Screen())
    ) as client:
        ids = await _seed(client, "jack", ("one", "1"), ("two", "2"))
        answer = await client.call_tool(
            "rebuild",
            {
                "agent": "jack",
                "messages": [
                    SYSTEM,
                    _mid("1.0", "user", "one"),
                    _mid("1.1", "assistant", "1"),
                    _mid("2.0", "user", "two"),
                    _mid("2.1", "assistant", "2"),
                    {"role": "user", "content": "now"},
                ],
                "state": {"kept": [f"{ids[0]}.0", f"{ids[0]}.1", f"{ids[1]}.0", f"{ids[1]}.1"]},
                "carried": 1,
                "prompt_window": 4000,
            },
        )
    data = answer.data
    assert data["state"]["state"]["kept"] == [f"{ids[1]}.0", f"{ids[1]}.1"]
    assert data["changed"] is True
    roles = [(m["role"], m.get("_mid")) for m in data["messages"]]
    assert roles == [
        ("system", None),
        ("user", f"{ids[1]}.0"),
        ("assistant", f"{ids[1]}.1"),
        ("user", None),
    ]
    texts = [m["content"] for m in data["messages"] if m["role"] == "user"]
    assert texts[0].startswith("two") and "[TURN:" in texts[0]
    assert texts[1] == "now", "the carried running opening survives"
    # Published: the restart replays the same keep-list.
    stored = TurnStore(agent_dir("jack") / "turns.db").context()
    assert stored == {
        "kind": "message_granularity",
        "state": {"kept": [f"{ids[1]}.0", f"{ids[1]}.1"]},
    }
    # The decision read the document, not the conversation array.
    document = ask.asked[0][-1]["content"]
    assert document.startswith("FIXED SYSTEM PROMPT")
    assert "MESSAGE ROWS" in document
    assert '"id": "1.0"' in document and '"id": "cur.0"' in document
    assert data["tokens"]


@pytest.mark.asyncio
async def test_an_unknown_keep_id_is_dropped_and_closure_keeps_the_opening() -> None:
    ask = Replies('{"keep": ["2.1", "9.9"], "recall": {}}')
    async with Client(
        build_context(_config(), embedder=EMBEDDER, ask=ask, screen=Screen())
    ) as client:
        ids = await _seed(client, "jack", ("one", "1"), ("two", "2"))
        answer = await client.call_tool(
            "rebuild",
            {
                "agent": "jack",
                "messages": [
                    SYSTEM,
                    _mid("1.0", "user", "one"),
                    _mid("1.1", "assistant", "1"),
                    _mid("2.0", "user", "two"),
                    _mid("2.1", "assistant", "2"),
                    {"role": "user", "content": "now"},
                ],
                "state": {"kept": [f"{ids[0]}.0", f"{ids[0]}.1", f"{ids[1]}.0", f"{ids[1]}.1"]},
                "carried": 1,
                "prompt_window": 4000,
            },
        )
    assert answer.data["state"]["state"]["kept"] == [f"{ids[1]}.0", f"{ids[1]}.1"], (
        "turn 2's opening is kept with its kept answer; the unknown id is ignored"
    )


@pytest.mark.asyncio
async def test_an_unreadable_keep_list_keeps_the_in_hand_rows() -> None:
    """A decision naming nothing shown (or prose) leaves the context as it was."""
    ask = Replies('{"keep": ["nope"], "recall": {}}')
    async with Client(
        build_context(_config(), embedder=EMBEDDER, ask=ask, screen=Screen())
    ) as client:
        ids = await _seed(client, "jack", ("one", "1"))
        answer = await client.call_tool(
            "rebuild",
            {
                "agent": "jack",
                "messages": [
                    SYSTEM,
                    _mid("1.0", "user", "one"),
                    _mid("1.1", "assistant", "1"),
                    {"role": "user", "content": "now"},
                ],
                "state": {"kept": [f"{ids[0]}.0", f"{ids[0]}.1"]},
                "carried": 1,
                "prompt_window": 4000,
            },
        )
    data = answer.data
    assert data["state"]["state"]["kept"] == [f"{ids[0]}.0", f"{ids[0]}.1"]
    assert data["changed"] is False
    assert "named no message" in data["decision"]


@pytest.mark.asyncio
async def test_recall_adds_turns_and_the_screen_keeps_messages() -> None:
    """First keep -> recall -> screen over kept + recalled rows -> state."""
    first = Replies('{"keep": ["1.0", "1.1"], "recall": {"query": "trump"}}')
    screened = Screen(
        json.dumps(
            {
                "keep": [
                    "1.0",
                    "1.1",
                    "3.0",
                    "3.1",
                ]
            }
        )
    )
    async with Client(
        build_context(
            _config(), embedder=EMBEDDER, ask=first, screen=screened
        )
    ) as client:
        ids = await _seed(
            client, "jack", ("about trump", "1"), ("other", "2"), ("trump again", "3")
        )
        answer = await client.call_tool(
            "rebuild",
            {
                "agent": "jack",
                "messages": [
                    SYSTEM,
                    _mid(f"{ids[0]}.0", "user", "about trump"),
                    _mid(f"{ids[0]}.1", "assistant", "1"),
                    {"role": "user", "content": "now"},
                ],
                "state": {"kept": [f"{ids[0]}.0", f"{ids[0]}.1"]},
                "carried": 1,
                "prompt_window": 4000,
            },
        )
    data = answer.data
    assert data["state"]["state"]["kept"] == [
        f"{ids[0]}.0",
        f"{ids[0]}.1",
        f"{ids[2]}.0",
        f"{ids[2]}.1",
    ]
    assert data["recalled_pool"] >= 2
    assert data["screen"] == ""
    assert any(f"{ids[2]}.0" in m.get("_mid", "") for m in data["messages"])


@pytest.mark.asyncio
async def test_over_budget_whole_turns_are_trimmed_earliest_first() -> None:
    """The message budget drops whole turns' kept blocks from the front."""
    keep_all = Replies(
        json.dumps(
            {
                "keep": ["1.0", "1.1", "2.0", "2.1", "cur.0"],
                "recall": {},
            }
        )
    )
    config = _config(window=2000, ceiling=0.04)
    async with Client(
        build_context(config, embedder=EMBEDDER, ask=keep_all, screen=Screen())
    ) as client:
        ids = await _seed(client, "jack", ("first " * 20, "answer " * 20), ("second " * 20, "again " * 20))
        answer = await client.call_tool(
            "rebuild",
            {
                "agent": "jack",
                "messages": [
                    SYSTEM,
                    _mid(f"{ids[0]}.0", "user", "first " * 20),
                    _mid(f"{ids[0]}.1", "assistant", "answer " * 20),
                    _mid(f"{ids[1]}.0", "user", "second " * 20),
                    _mid(f"{ids[1]}.1", "assistant", "again " * 20),
                    {"role": "user", "content": "now"},
                ],
                "state": {"kept": [f"{ids[0]}.0", f"{ids[0]}.1", f"{ids[1]}.0", f"{ids[1]}.1"]},
                "carried": 1,
                "prompt_window": 2000,
            },
        )
    data = answer.data
    assert data["trimmed"] >= 1
    assert data["state"]["state"]["kept"] == [f"{ids[1]}.0", f"{ids[1]}.1"], (
        "the earliest whole turn went first"
    )
    assert data["changed"] is True


@pytest.mark.asyncio
async def test_pages_union_their_keeps_across_the_in_hand_turns() -> None:
    """A tiny prompt window pages the rows; one call per page; the union is kept."""
    ask = Replies(
        json.dumps({"keep": ["1.0", "1.1"], "recall": {}}),
        json.dumps({"keep": ["2.0", "2.1", "cur.0"], "recall": {}}),
    )
    config = _config(
        window=1200,
        decision_output=200,
    )
    async with Client(
        build_context(config, embedder=EMBEDDER, ask=ask, screen=Screen())
    ) as client:
        ids = await _seed(
            client, "jack", ("one " * 100, "1 " * 100), ("two " * 100, "2 " * 100)
        )
        answer = await client.call_tool(
            "rebuild",
            {
                "agent": "jack",
                "messages": [
                    SYSTEM,
                    _mid(f"{ids[0]}.0", "user", "one " * 100),
                    _mid(f"{ids[0]}.1", "assistant", "1 " * 100),
                    _mid(f"{ids[1]}.0", "user", "two " * 100),
                    _mid(f"{ids[1]}.1", "assistant", "2 " * 100),
                    {"role": "user", "content": "now"},
                ],
                "state": {"kept": [f"{ids[0]}.0", f"{ids[0]}.1", f"{ids[1]}.0", f"{ids[1]}.1"]},
                "carried": 1,
                "prompt_window": 1200,
            },
        )
    assert len(ask.asked) >= 2, "the rows were paged"
    assert answer.data["state"]["state"]["kept"] == [
        f"{ids[0]}.0",
        f"{ids[0]}.1",
        f"{ids[1]}.0",
        f"{ids[1]}.1",
    ], "the union of every page's keep"


@pytest.mark.asyncio
async def test_the_first_keep_pages_every_row_even_when_kept_rows_exceed_budget() -> None:
    """Both keeps page all rows under the decision input limit; the trim is the bound."""
    ask = Replies(
        json.dumps({"keep": ["1.0", "1.1"], "recall": {}}),
        json.dumps({"keep": ["2.0", "2.1", "cur.0"], "recall": {}}),
    )
    config = _config(
        window=1200,
        ceiling=0.1,
        decision_output=200,
    )
    async with Client(
        build_context(config, embedder=EMBEDDER, ask=ask, screen=Screen())
    ) as client:
        ids = await _seed(
            client, "jack", ("one " * 100, "1 " * 100), ("two " * 100, "2 " * 100)
        )
        answer = await client.call_tool(
            "rebuild",
            {
                "agent": "jack",
                "messages": [
                    SYSTEM,
                    _mid(f"{ids[0]}.0", "user", "one " * 100),
                    _mid(f"{ids[0]}.1", "assistant", "1 " * 100),
                    _mid(f"{ids[1]}.0", "user", "two " * 100),
                    _mid(f"{ids[1]}.1", "assistant", "2 " * 100),
                    {"role": "user", "content": "now"},
                ],
                "state": {
                    "kept": [
                        f"{ids[0]}.0",
                        f"{ids[0]}.1",
                        f"{ids[1]}.0",
                        f"{ids[1]}.1",
                    ]
                },
                "carried": 1,
                "prompt_window": 1200,
            },
        )
    assert len(ask.asked) == 2, (
        "the first page's keep spent the message budget, but paging continues "
        "under the decision input budget"
    )
    assert answer.data["state"]["state"]["kept"] == []
    assert answer.data["trimmed"] == 4


@pytest.mark.asyncio
async def test_the_screen_pages_keep_first_then_hit_rank_and_pages_all() -> None:
    """Screen pages: first-keep rows first, then recalled turns by hit rank."""
    ask = Replies(
        json.dumps({"keep": ["1.0", "1.1"], "recall": {"query": "trump"}})
    )
    screen = ScreenKeeper()
    config = _config(
        window=1200,
        ceiling=0.3,
        decision_output=200,
    )
    async with Client(
        build_context(
            config,
            embedder=RankedEmbedder(),
            ask=ask,
            screen=screen,
        )
    ) as client:
        ids = await _seed(
            client,
            "jack",
            ("one " * 100, "1 " * 100),
            ("second trump " * 50, "second " * 100),
            ("top trump " * 50, "top " * 100),
        )
        answer = await client.call_tool(
            "rebuild",
            {
                "agent": "jack",
                "messages": [
                    SYSTEM,
                    _mid(f"{ids[0]}.0", "user", "one " * 100),
                    _mid(f"{ids[0]}.1", "assistant", "1 " * 100),
                    {"role": "user", "content": "now"},
                ],
                "state": {"kept": [f"{ids[0]}.0", f"{ids[0]}.1"]},
                "carried": 1,
                "prompt_window": 1200,
            },
        )
    data = answer.data
    assert data["recalled_pool"] == 4, (
        "recall carried both turns' messages; no budget cut before the screen"
    )
    assert len(screen.asked) == 3, (
        "all merged rows are paged under the decision input budget"
    )
    first = _shown_ids(screen.asked[0][-1]["content"])
    assert first[:2] == [f"{ids[0]}.0", f"{ids[0]}.1"]
    assert "cur.0" in first
    second = _shown_ids(screen.asked[1][-1]["content"])
    assert second and all(mid.startswith(f"{ids[2]}.") for mid in second), (
        "the hit-ranked turn (ids[2], scoring top) is the next page"
    )
    third = _shown_ids(screen.asked[2][-1]["content"])
    assert third and all(mid.startswith(f"{ids[1]}.") for mid in third), (
        "the lower-ranked hit follows in hit-rank order"
    )
    assert data["state"]["state"]["kept"] == [
        f"{ids[2]}.0",
        f"{ids[2]}.1",
    ], "the budget trim kept the newer top-ranked turn"
    assert data["trimmed"] >= 2


@pytest.mark.asyncio
async def test_the_decision_document_fits_the_decision_budget() -> None:
    """Each decision call's system + user document fits the prompt window."""

    seen: list[int] = []

    async def ask(agent: str, subagent: str, model: str, messages: list[Any], *, usage: str = "") -> str:
        # What the production decision_call sends: the rendered system contract
        # plus the page's user document.
        doc = messages[-1]["content"]
        seen.append(estimate_text_tokens(doc))
        return '{"keep": ["1.0", "1.1", "cur.0"], "recall": {}}'

    async with Client(
        build_context(_config(window=600), embedder=EMBEDDER, ask=ask, screen=Screen())
    ) as client:
        ids = await _seed(
            client,
            "jack",
            ("q " + "word " * 200, "a " + "word " * 200),
        )
        await client.call_tool(
            "rebuild",
            {
                "agent": "jack",
                "messages": [
                    SYSTEM,
                    _mid(f"{ids[0]}.0", "user", "q " + "word " * 200),
                    _mid(f"{ids[0]}.1", "assistant", "a " + "word " * 200),
                    {"role": "user", "content": "now"},
                ],
                "state": {"kept": [f"{ids[0]}.0", f"{ids[0]}.1"]},
                "carried": 1,
                "prompt_window": 600,
            },
        )
    assert seen, "the document was decided over"
    # The document carries the header and rows under the page budget; the
    # output reservation and instruction are what is left of the window.
    assert max(seen) < 600


# ── the transient trim ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_trim_rpc_returns_the_new_hidden_ids_and_keeps_fixed_rows() -> None:
    # The model names cur.2 (the result) but not cur.1 (its call): the exchange
    # stays whole; the historical turn is not named and hides whole.
    selector = Selector(json.dumps({"keep": ["cur.0", "cur.2", "cur.3"]}))
    async with Client(
        build_context(_config(), embedder=EMBEDDER, select=selector)
    ) as client:
        ids = await _seed(client, "jack", ("saved q", "saved a"))
        answer = await client.call_tool(
            "trim",
            {
                "agent": "jack",
                "messages": [
                    SYSTEM,
                    _mid(f"{ids[0]}.0", "user", "saved q"),
                    _mid(f"{ids[0]}.1", "assistant", "saved a"),
                    {"role": "user", "content": "now"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "echo", "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c1", "content": "echoed"},
                    {"role": "assistant", "content": "done"},
                ],
                "state": {"kept": [f"{ids[0]}.0", f"{ids[0]}.1"]},
                "hidden": [],
                "carried": 4,
                "prompt_window": 4000,
            },
        )
    data = answer.data
    assert data["dropped"] == [f"{ids[0]}.0", f"{ids[0]}.1"], (
        "the half-named exchange stayed whole; the unnamed turn hid whole"
    )
    assert data["hidden"] == [f"{ids[0]}.0", f"{ids[0]}.1"]
    assert data["seen"] == 6, "the 6 visible rows: 2 saved + 4 running"
    assert data["tokens"]


@pytest.mark.asyncio
async def test_a_trim_decision_failure_keeps_the_view() -> None:
    async def down(*_args: Any, **_kwargs: Any) -> str:
        raise RuntimeError("the selector is down")

    async with Client(
        build_context(_config(), embedder=EMBEDDER, select=down)
    ) as client:
        await _seed(client, "jack", ("saved q", "saved a"))
        answer = await client.call_tool(
            "trim",
            {
                "agent": "jack",
                "messages": [
                    SYSTEM,
                    {"role": "user", "content": "now"},
                    {"role": "assistant", "content": "done"},
                ],
                "state": {"kept": []},
                "hidden": [],
                "carried": 2,
                "prompt_window": 4000,
            },
        )
    assert answer.data["dropped"] == []
    assert "selector is down" in answer.data["decision"]


# ── the turn, end to end ─────────────────────────────────────────────────────


def _agent_config(*, window: int = 4000, **changes: Any):
    config = _config(window=window, **changes)
    config = replace(
        config,
        mcp={"fake": ToolServerSettings(name="fake", command="in-memory")},
    )
    return with_tool_load(config, "fake__echo")


async def _run_turn(
    cfg: Any,
    backend: FakeBackend,
    *,
    ask: Any,
    select: Any = None,
    screen: Any = None,
    on_progress: Any = None,
    prompt: str = "look something up",
    follow_up: str | None = None,
) -> Any:
    holder: dict[str, Any] = {}
    hub_client = Client(
        build_hub(
            cfg,
            transports=plugin_transports(
                cfg,
                {
                    "fake": lambda settings: upstream_server(),
                    "agent": lambda settings: holder["server"],
                },
            ),
            embedder=StubEmbedder(),
        )
    )
    context_client = Client(
        build_context(
            cfg, embedder=StubEmbedder(), ask=ask, select=select, screen=screen
        )
    )
    server = build_agent(
        cfg,
        backend=backend,
        context_client=context_client,
        hub_client=hub_client,
    )
    holder["server"] = server
    async with hub_client, context_client:
        await wait_until_settled(hub_client)
        async with Client(server) as client:
            answer = await client.call_tool(
                "send_message",
                {"agent": DEFAULT_AGENT, "prompt": prompt},
                progress_handler=on_progress,
            )
            if follow_up is not None:
                answer = await client.call_tool(
                    "send_message",
                    {"agent": DEFAULT_AGENT, "prompt": follow_up},
                )
            return answer


@pytest.mark.asyncio
async def test_a_turn_runs_on_message_granularity_and_its_view_has_no_ids(
    tmp_path, monkeypatch
) -> None:
    """The automatic select runs; the agent's messages carry no ids or notes."""
    monkeypatch.setenv(DATA_ENV_VAR, str(a_home(tmp_path)))
    cfg = _agent_config()
    ask = Replies('{"keep": ["cur.0"], "recall": {}}')
    backend = FakeBackend(
        ScriptedTurn(result=StreamChatResult(text="done", stop_reason="stop"))
    )
    answer = await _run_turn(cfg, backend, ask=ask, screen=Screen())
    assert answer.data["text"] == "done"
    assert ask.asked, "the automatic _context_select asked the decision model"
    final = backend.calls[-1][0]
    for message in final:
        content = message.content
        text = content if isinstance(content, str) else json.dumps(content)
        assert "[MESSAGE:" not in text
    tool_names = {spec.name for spec in backend.calls[-1][1]}
    assert "_context_select" in tool_names
    assert "_context_trim" in tool_names
    assert "_context_rebuild" not in tool_names, "the dual tools are not loaded"


@pytest.mark.asyncio
async def test_the_dead_end_regression_a_turn_larger_than_the_window_is_reduced(
    tmp_path, monkeypatch
) -> None:
    """**One stored turn larger than the prompt window is reduced and the turn runs.**

    The raw trajectory of the first turn exceeds the window whole; a
    message-level keep drops its big tool exchange while keeping its opening
    message, so the next turn fits and its model call succeeds.  The saved row
    keeps every message the turn ever had.
    """
    monkeypatch.setenv(DATA_ENV_VAR, str(a_home(tmp_path)))
    window = 800
    cfg = _agent_config(window=window)
    huge = "word " * 1200  # far past the window in tokens

    def rows_of(document: str) -> list[dict[str, Any]]:
        return [
            json.loads(line)
            for line in document.splitlines()
            if line.startswith('{"id"')
        ]

    async def select_decides(
        agent: str, subagent: str, model: str, messages: list[Any], *, usage: str = ""
    ) -> str:
        document = messages[-1]["content"]
        # Keep only each turn's opening message: drop the huge exchange and the
        # closing answer of the stored turn.
        keep = [
            row["id"]
            for row in rows_of(document)
            if row["id"].endswith(".0")
        ]
        return json.dumps({"keep": keep, "recall": {}})

    backend = FakeBackend(
        ScriptedTurn(
            result=StreamChatResult(
                tool_calls=(
                    ToolCall(id="c1", name="fake__echo", arguments={"text": huge}),
                ),
                stop_reason="tool_calls",
            )
        ),
        ScriptedTurn(result=StreamChatResult(text="first done", stop_reason="stop")),
        ScriptedTurn(result=StreamChatResult(text="done", stop_reason="stop")),
    )
    answer = await _run_turn(
        cfg, backend, ask=select_decides, screen=Screen(), follow_up="again"
    )
    assert answer.data["text"] == "done"

    # The first turn's raw row is larger than the window.
    rows = json.loads(
        sqlite3.connect(agent_dir(DEFAULT_AGENT) / "turns.db")
        .execute("SELECT messages FROM turn ORDER BY rowid ASC LIMIT 1")
        .fetchone()[0]
    )
    assert estimate_turn_tokens(rows) > window, "the premise: one turn over the window"

    # The second turn's first model request fits the prompt window: the
    # message-level keep dropped the big exchange and kept the opening.
    assert len(backend.calls) == 3
    first_call = backend.calls[2][0]
    assert estimate_turn_tokens([m.to_record() for m in first_call]) <= window
    assert not any(
        m.role == "tool" and huge[:30] in str(m.content) for m in first_call
    ), "the big result was dropped from the view"
    assert any(
        isinstance(m.content, str) and "look something up" in m.content
        for m in first_call
    ), "the turn's opening message is kept"
    # The saved row still holds every message it ever had, the big result included.
    assert any(huge[:30] in str(message.get("content")) for message in rows)
    assert len(rows) >= 5, "the opening, the select pair, the exchange, the answer"
    closing = rows[-1]
    assert closing["role"] == "assistant" and closing["content"] == "first done"


@pytest.mark.asyncio
async def test_the_parameterless_trim_tool_triggers_the_decision_in_its_body(
    tmp_path, monkeypatch
) -> None:
    """The model calls `_context_trim` with `{}`; the decision is asked inside."""
    monkeypatch.setenv(DATA_ENV_VAR, str(a_home(tmp_path)))
    cfg = _agent_config(compact_at=0.0)
    events: list[Any] = []

    async def on_progress(progress: Any, total: Any, message: Any) -> None:
        event = decode(message or "")
        if event is not None:
            events.append(event)

    async def select_decides(
        agent: str,
        subagent: str,
        model: str,
        messages: list[Any],
        selectable: list[str],
        *,
        usage: str = "",
    ) -> str:
        document = messages[-1]["content"]
        rows = [
            json.loads(line)
            for line in document.splitlines()
            if line.startswith('{"id"')
        ]
        # Drop the earlier echo exchange (its call and result); the newer one
        # and the running frontier stay.
        keep = [row["id"] for row in rows if "old" not in row["text"]]
        return json.dumps({"keep": keep})

    backend = FakeBackend(
        ScriptedTurn(
            result=StreamChatResult(
                tool_calls=(
                    ToolCall(id="c1", name="fake__echo", arguments={"text": "old"}),
                ),
                stop_reason="tool_calls",
            )
        ),
        ScriptedTurn(
            result=StreamChatResult(
                tool_calls=(
                    ToolCall(id="c2", name="fake__echo", arguments={"text": "keep"}),
                ),
                stop_reason="tool_calls",
            )
        ),
        ScriptedTurn(
            result=StreamChatResult(
                tool_calls=(ToolCall(id="c3", name="_context_trim", arguments={}),),
                stop_reason="tool_calls",
            )
        ),
        ScriptedTurn(result=StreamChatResult(text="done", stop_reason="stop")),
    )
    answer = await _run_turn(
        cfg, backend, ask=Replies("{}"), select=select_decides, on_progress=on_progress
    )
    assert answer.data["text"] == "done"
    compacted = [event for event in events if isinstance(event, ViewCompacted)]
    assert compacted, "the trim announced the hidden set"
    assert any(mid.startswith(CURRENT_PREFIX) for mid in compacted[-1].hidden)
    # The model's last call no longer carries the dropped result.
    final = backend.calls[-1][0]
    assert not any(
        m.role == "tool" and "old" in str(m.content) for m in final
    ), "the dropped result left the view"
    assert any(m.role == "tool" and "keep" in str(m.content) for m in final)
