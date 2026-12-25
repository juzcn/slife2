"""The replay lane: trace events -> counterfactual policies -> metrics."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client

from slife2.lab import replay
from slife2.lab.trace import read_events, trace_file
from slife2.libs.host.config import default_config
from slife2.libs.host.context_config import load_context_config
from slife2.plugins.context.server import build_server
from tests.fakes import StubEmbedder

pytestmark = pytest.mark.unit

EMBEDDER = StubEmbedder()
SYSTEM = {"role": "system", "content": "You are jack."}

LAB_CONFIG = """\
version: 1
policies:
  whole_turn:
    kind: whole_turn
    ceiling: 0.8
    recall_page_limit: 80
    min_similarity: 0.52
    keyword_weight: 1.0
    rerank_min_score: 0.3
  whole_turn_tiny:
    kind: whole_turn
    ceiling: 0.0001
trace:
  enabled: true
  path: runtime/context-trace
eval:
  policies: [whole_turn]
  ceiling_sweep: []
  out: runtime/eval-report.json
"""


def _home(home: Path) -> Path:
    (home / "context.yaml").write_text(LAB_CONFIG, encoding="utf-8")
    return home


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


class Screen:
    async def __call__(
        self,
        agent: str,
        subagent: str,
        model: str,
        messages: list[dict[str, Any]],
    ) -> str:
        ids = [
            int(json.loads(match.group(1))["turn_id"])
            for message in messages
            if isinstance(message.get("content"), str)
            for match in re.finditer(r"\[TURN:(\{[^}]*\})", message["content"])
        ]
        return json.dumps({"keep": {"turn_ids": ids}})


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


async def _traced(home: Path, *, window: int = 1000) -> None:
    """Run one traced rebuild and leave its trace and store under *home*."""
    config = replace(
        _config_with_window(window),
        context_config=load_context_config(home / "context.yaml"),
    )
    server = build_server(
        config,
        embedder=EMBEDDER,
        ask=Replies('{"keep": {"turn_ids": [1]}, "recall": {"query": "trump"}}'),
        screen=Screen(),
    )
    async with Client(server) as client:
        for question, answer in (("trump one", "1"), ("trump " + "word " * 10, "2")):
            await client.call_tool(
                "remember",
                {
                    "agent": "jack",
                    "messages": [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ],
                },
            )
        await client.call_tool(
            "rebuild",
            {
                "agent": "jack",
                "messages": [
                    SYSTEM,
                    {"role": "user", "content": "one"},
                    {"role": "assistant", "content": "1"},
                ],
                "turn_ids": [1],
            },
        )


@pytest.mark.asyncio
async def test_replaying_the_recorded_policy_reproduces_the_selection(
    isolated_runtime: Path, tmp_path: Path
) -> None:
    home = _home(isolated_runtime)
    await _traced(home)
    out = tmp_path / "report.json"
    report = replay.run(home, out=out)

    assert report["events"] == 1
    assert report["decisions"]["keep_listed"] == 1
    assert report["decisions"]["recall_asked"] == 1
    assert report["decisions"]["recall_found"] == 1
    assert report["decisions"]["screen_ran"] == 1
    assert report["decisions"]["changed"] == 1
    assert report["decisions"]["recall_status_asked"] == 1

    assert len(report["policies"]) == 1
    row = report["policies"][0]
    assert row["policy"] == "whole_turn"
    assert row["ceiling"] == "policy"
    assert row["replayed"] == 1 and row["unreplayable"] == 0
    assert row["matches_recorded"] == 1
    assert row["matches_recorded_rate"] == 1.0
    assert row["overflow"] == 0
    event = read_events(trace_file(home / "runtime" / "context-trace", "jack"))[0]
    assert row["tokens"]["max"] == event["rendered"]["tokens"]

    corpus = next(iter(report["corpus"].values()))
    assert corpus["turns"] == 2
    assert corpus["turn_tokens"]["max"] > 0
    shares = [part["share"] for part in corpus["composition"].values()]
    assert abs(sum(shares) - 1.0) < 0.01

    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["events"] == 1
    assert written["policies"] == report["policies"]


@pytest.mark.asyncio
async def test_two_named_definitions_are_compared_by_name(
    isolated_runtime: Path, tmp_path: Path
) -> None:
    home = _home(isolated_runtime)
    await _traced(home)
    report = replay.run(
        home, policies=["whole_turn", "whole_turn_tiny"], out=tmp_path / "report.json"
    )
    assert [row["policy"] for row in report["policies"]] == [
        "whole_turn",
        "whole_turn_tiny",
    ]
    assert report["policies"][0]["matches_recorded"] == 1
    assert report["policies"][1]["headroom_none"] == 1


@pytest.mark.asyncio
async def test_an_undefined_policy_name_is_a_clean_cli_refusal(
    isolated_runtime: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = _home(isolated_runtime)
    await _traced(home)
    code = replay.main(
        ["--home", str(home), "--policy", "nope", "--out", str(tmp_path / "r.json")]
    )
    assert code == 2
    assert "not a defined policy" in capsys.readouterr().err


@pytest.mark.asyncio
async def test_a_ceiling_sweep_replays_the_same_pool_under_each_ceiling(
    isolated_runtime: Path, tmp_path: Path
) -> None:
    home = _home(isolated_runtime)
    await _traced(home)
    report = replay.run(home, ceilings=[0.0001, 0.8], out=tmp_path / "report.json")
    low, high = report["policies"]
    assert low["ceiling"] == 0.0001
    assert low["headroom_none"] == 1
    assert low["matches_recorded"] == 0
    assert high["ceiling"] == 0.8
    assert high["matches_recorded"] == 1
    assert high["headroom_none"] == 0


@pytest.mark.asyncio
async def test_a_missing_turn_store_is_reported_not_hidden(
    isolated_runtime: Path, tmp_path: Path
) -> None:
    home = _home(isolated_runtime)
    await _traced(home)
    source = trace_file(home / "runtime" / "context-trace", "jack")
    event = read_events(source)[0]
    event["database"] = str(tmp_path / "no-such-store.db")
    orphan = tmp_path / "orphan.jsonl"
    orphan.write_text(json.dumps(event) + "\n", encoding="utf-8")
    report = replay.run(home, trace=orphan, out=tmp_path / "report.json")
    row = report["policies"][0]
    assert row["events"] == 1
    assert row["replayed"] == 0
    assert row["unreplayable"] == 1
    assert row["failures"] == ["the turn store is missing"]


def test_a_damaged_trace_line_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not JSON"):
        read_events(path)


@pytest.mark.asyncio
async def test_the_corpus_composition_separates_thinking_from_text(
    isolated_runtime: Path, tmp_path: Path
) -> None:
    home = _home(isolated_runtime)
    config = replace(
        _config_with_window(1000),
        context_config=load_context_config(home / "context.yaml"),
    )
    server = build_server(
        config,
        embedder=EMBEDDER,
        ask=Replies('{"keep": {"turn_ids": [1]}, "recall": {}}'),
    )
    async with Client(server) as client:
        await client.call_tool(
            "remember",
            {
                "agent": "jack",
                "messages": [
                    {"role": "user", "content": "trump one"},
                    {
                        "role": "assistant",
                        "content": "1",
                        "thinking": "trump " * 40,
                    },
                ],
            },
        )
        await client.call_tool(
            "rebuild",
            {
                "agent": "jack",
                "messages": [SYSTEM, {"role": "user", "content": "one"}],
                "turn_ids": [1],
            },
        )
    report = replay.run(home, out=tmp_path / "report.json")
    corpus = next(iter(report["corpus"].values()))
    composition = corpus["composition"]
    assert composition["thinking"]["tokens"] > composition["assistant"]["tokens"]
    assert composition["user"]["tokens"] > 0


@pytest.mark.asyncio
async def test_the_cli_writes_the_report(
    isolated_runtime: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = _home(isolated_runtime)
    await _traced(home)
    out = tmp_path / "cli-report.json"
    code = replay.main(
        [
            "--home",
            str(home),
            "--policy",
            "whole_turn",
            "--ceiling",
            "0.8",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert out.is_file()
    printed = capsys.readouterr().out
    assert "events=1" in printed
    assert "policy=whole_turn ceiling=0.8" in printed
    assert "report:" in printed
