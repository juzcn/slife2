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
from slife2.libs.store.db import TurnStore
from slife2.plugins.context.server import build_server
from tests.fakes import StubEmbedder

pytestmark = pytest.mark.unit

EMBEDDER = StubEmbedder()
SYSTEM = {"role": "system", "content": "You are jack."}

LAB_CONFIG = """\
version: 2
tool_schema:
  tool_load:
    policy: default
    policies:
      default:
        kind: autoload_unload
messages:
  tool_result:
    policy: keep_head_dump
    policies:
      keep_head_dump:
        kind: keep_head_dump
  live_context:
    policy: dual_granularity
    policies:
      dual_granularity:
        kind: dual_granularity
        ceiling: 0.8
        recall_page_limit: 80
        min_similarity: 0.52
        keyword_weight: 1.0
        rerank_min_score: 0.3
        compact_at: 0.9
      dual_granularity_tiny:
        kind: dual_granularity
        ceiling: 0.0001
trace:
  enabled: true
  path: runtime/context-trace
eval:
  policies: [dual_granularity]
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
                "state": {"turn_ids": [1]},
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
    assert row["policy"] == "dual_granularity"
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


def test_replay_with_no_trace_directory_reports_no_events(
    isolated_runtime: Path, tmp_path: Path
) -> None:
    """A home that never enabled tracing has no trace directory to open.

    The shipped `context.yaml` leaves `trace.enabled: false`, so replay on a
    fresh home is the empty report — not an attempt to open the missing
    directory as a trace file.
    """
    home = _home(isolated_runtime)
    out = tmp_path / "report.json"
    report = replay.run(home, out=out)
    assert report["events"] == 0
    assert report["trace_files"] == []
    assert report["policies"][0]["replayed"] == 0
    assert json.loads(out.read_text(encoding="utf-8"))["events"] == 0


def test_an_explicit_missing_trace_is_refused(
    isolated_runtime: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = _home(isolated_runtime)
    missing = tmp_path / "missing.jsonl"
    code = replay.main(
        [
            "--home",
            str(home),
            "--trace",
            str(missing),
            "--out",
            str(tmp_path / "r.json"),
        ]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "no trace" in err and str(missing) in err


def test_a_bad_ceiling_is_a_clean_cli_refusal(
    isolated_runtime: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = _home(isolated_runtime)
    for ceiling in ("0", "2"):
        code = replay.main(
            [
                "--home",
                str(home),
                "--ceiling",
                ceiling,
                "--out",
                str(tmp_path / "r.json"),
            ]
        )
        assert code == 2
        err = capsys.readouterr().err
        assert "ceiling" in err and "window fraction" in err


@pytest.mark.asyncio
async def test_a_recorded_no_headroom_recall_is_replayed_as_no_headroom(
    isolated_runtime: Path, tmp_path: Path
) -> None:
    """The live recall checks the budget before retrieving; replay must too.

    A kept turn heavier than the ceiling leaves a non-positive budget, so the
    live rebuild skips the recall and reports `headroom: none` with nothing over
    budget.  Replay must count that event as headroom-none rather than reading
    the recorded empty candidate pool as an ordinary recall that found nothing.
    """
    home = _home(isolated_runtime)
    config = replace(
        _config_with_window(1000),
        context_config=load_context_config(home / "context.yaml"),
    )
    server = build_server(
        config,
        embedder=EMBEDDER,
        ask=Replies('{"keep": {"turn_ids": [1]}, "recall": {"query": "trump"}}'),
        screen=Screen(),
    )
    async with Client(server) as client:
        for question, answer in (
            ("trump " + "word " * 1200, "1"),
            ("trump two", "2"),
        ):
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
        answer = await client.call_tool(
            "rebuild",
            {
                "agent": "jack",
                "messages": [
                    SYSTEM,
                    {"role": "user", "content": "one"},
                    {"role": "assistant", "content": "1"},
                ],
                "state": {"turn_ids": [1]},
            },
        )

    assert answer.data["headroom"] == "none"
    assert answer.data["over_budget"] == []
    report = replay.run(home, out=tmp_path / "report.json")
    row = report["policies"][0]
    assert row["replayed"] == 1
    assert row["headroom_none"] == 1
    assert row["over_budget_turns"] == 0
    assert row["over_budget_events"] == 0
    assert row["matches_recorded"] == 1


@pytest.mark.asyncio
async def test_a_damaged_turn_body_is_reported_not_replayed(
    isolated_runtime: Path, tmp_path: Path
) -> None:
    """A row whose body cannot be read fails the replay, as it fails the rebuild.

    Reading it as an empty turn would silently drop it from the rendered estimate
    while still counting the event as a match.
    """
    import sqlite3

    home = _home(isolated_runtime)
    await _traced(home)
    event = read_events(trace_file(home / "runtime" / "context-trace", "jack"))[0]
    assert event["recall"]["order"] == [2]
    with sqlite3.connect(event["database"]) as connection:
        connection.execute(
            "UPDATE turn SET messages = ? WHERE rowid = 2", ('"not messages"',)
        )
    report = replay.run(home, out=tmp_path / "report.json")
    row = report["policies"][0]
    assert row["replayed"] == 0
    assert row["unreplayable"] == 1
    assert any("unreadable" in failure for failure in row["failures"])


@pytest.mark.asyncio
async def test_two_named_definitions_are_compared_by_name(
    isolated_runtime: Path, tmp_path: Path
) -> None:
    home = _home(isolated_runtime)
    await _traced(home)
    report = replay.run(
        home,
        policies=["dual_granularity", "dual_granularity_tiny"],
        out=tmp_path / "report.json",
    )
    assert [row["policy"] for row in report["policies"]] == [
        "dual_granularity",
        "dual_granularity_tiny",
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
    assert low["over_budget_turns"] == 0, "no recall ran, so none is over budget"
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
                "state": {"turn_ids": [1]},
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
            "dual_granularity",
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
    assert "policy=dual_granularity ceiling=0.8" in printed
    assert "report:" in printed


class RerankingEmbedder(StubEmbedder):
    """Scores a document containing a marker 1.0 and the rest 0.05."""

    async def rerank(
        self, query: str, documents: list[str], top_n: int | None = None
    ) -> list[tuple[int, float]] | None:
        return [
            (index, 1.0 if "important" in document else 0.05)
            for index, document in enumerate(documents)
        ]


FLOOR_CONFIG = """\
version: 2
tool_schema:
  tool_load:
    policy: default
    policies:
      default:
        kind: autoload_unload
messages:
  tool_result:
    policy: keep_head_dump
    policies:
      keep_head_dump:
        kind: keep_head_dump
  live_context:
    policy: dual_granularity
    policies:
      dual_granularity:
        kind: dual_granularity
        ceiling: 0.8
        recall_page_limit: 80
        min_similarity: 0.52
        keyword_weight: 1.0
        rerank_min_score: 0.3
        compact_at: 0.9
      low_floor:
        kind: dual_granularity
        ceiling: 0.8
        rerank_min_score: 0.0
      different_weight:
        kind: dual_granularity
        ceiling: 0.8
        keyword_weight: 0.5
trace:
  enabled: true
  path: runtime/context-trace
eval:
  policies: [dual_granularity]
  ceiling_sweep: []
  out: runtime/eval-report.json
"""


async def _traced_with_rerank(home: Path) -> None:
    config = replace(
        _config_with_window(1000),
        context_config=load_context_config(home / "context.yaml"),
    )
    server = build_server(
        config,
        embedder=RerankingEmbedder(),
        ask=Replies(
            '{"keep": {"turn_ids": []}, "recall": {"query": "trump important"}}'
        ),
        screen=Screen(),
    )
    async with Client(server) as client:
        for question, answer in (
            ("trump one", "1"),
            ("trump important two", "2"),
            ("trump three", "3"),
        ):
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
                    {"role": "user", "content": "what about trump important?"},
                ],
                "state": {"turn_ids": []},
            },
        )


@pytest.mark.asyncio
async def test_replay_reapplies_the_recorded_score_floors(
    isolated_runtime: Path, tmp_path: Path
) -> None:
    """A counterfactual floor selects from the recorded funnel, not its result.

    The live rebuild kept only the reranked turn above `0.3`; replaying the
    same funnel with `rerank_min_score: 0.0` brings the below-floor candidates
    back, while the recorded definition still reproduces the live selection.
    """
    home = isolated_runtime
    (home / "context.yaml").write_text(FLOOR_CONFIG, encoding="utf-8")
    await _traced_with_rerank(home)
    event = read_events(trace_file(home / "runtime" / "context-trace", "jack"))[0]
    assert event["recall"]["order"] == [2]
    store = TurnStore(Path(event["database"]))
    loaded = load_context_config(home / "context.yaml")

    recorded = replay.replay_event(
        event, store, loaded.messages_named("dual_granularity")
    )
    loosened = replay.replay_event(event, store, loaded.messages_named("low_floor"))
    assert recorded.target == [2] and recorded.matches_recorded
    assert loosened.target == [1, 2, 3]
    assert not loosened.matches_recorded

    report = replay.run(
        home,
        policies=["dual_granularity", "low_floor", "different_weight"],
        out=tmp_path / "report.json",
    )
    rows = {row["policy"]: row for row in report["policies"]}
    assert rows["dual_granularity"]["matches_recorded"] == 1
    assert rows["dual_granularity"]["inherited_differences"] == []
    assert rows["dual_granularity"]["inherited_settings"] == [
        "keyword_weight",
        "recall_page_limit",
    ]
    assert rows["low_floor"]["matches_recorded"] == 0
    assert rows["different_weight"]["matches_recorded"] == 1
    assert rows["different_weight"]["inherited_differences"] == ["keyword_weight"]
    assert rows["dual_granularity"]["replayed_settings"] == [
        "ceiling",
        "min_similarity",
        "rerank_min_score",
    ]


@pytest.mark.asyncio
async def test_labels_score_the_funnel_and_each_policy(
    isolated_runtime: Path, tmp_path: Path
) -> None:
    home = isolated_runtime
    (home / "context.yaml").write_text(FLOOR_CONFIG, encoding="utf-8")
    await _traced_with_rerank(home)
    event = read_events(trace_file(home / "runtime" / "context-trace", "jack"))[0]
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        json.dumps({"event": event["id"], "relevant": [2]})
        + "\n"
        + json.dumps({"event": "not-an-event", "relevant": [1]})
        + "\n",
        encoding="utf-8",
    )
    report = replay.run(
        home,
        policies=["dual_granularity", "low_floor"],
        labels=labels,
        out=tmp_path / "report.json",
    )
    recall = report["recall"]
    assert recall["labels"] == 2
    assert recall["matched"] == 1
    assert recall["unmatched"] == ["not-an-event"]
    selected = recall["stages"]["selected"]
    assert selected["events"] == 1
    assert selected["recall_at"]["1"] == 1.0
    assert selected["mrr"] == 1.0
    assert recall["selection"]["pre_screen_recall"] == 1.0
    assert recall["selection"]["final_recall"] == 1.0
    assert recall["selection"]["final_precision"] == 1.0

    rows = {row["policy"]: row for row in report["policies"]}
    assert rows["dual_granularity"]["labeled_events"] == 1
    assert rows["dual_granularity"]["context_recall"] == 1.0
    assert rows["dual_granularity"]["context_precision"] == 1.0
    assert rows["dual_granularity"]["hit_rate"] == 1.0
    assert rows["low_floor"]["context_recall"] == 1.0
    assert rows["low_floor"]["context_precision"] == 0.3333
    assert "context_recall" in rows["dual_granularity"]["intervals"]
    comparison = report["comparisons"][0]
    assert comparison["context_recall"]["events"] == 1
    assert comparison["context_recall"]["mean_diff"] == 0.0


@pytest.mark.asyncio
async def test_a_labels_file_and_csv_exports_are_validated_and_written(
    isolated_runtime: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = _home(isolated_runtime)
    await _traced(home)
    event = read_events(trace_file(home / "runtime" / "context-trace", "jack"))[0]
    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        json.dumps({"event": event["id"], "relevant": [2]}) + "\n",
        encoding="utf-8",
    )
    csv_out = tmp_path / "summary.csv"
    outcomes = tmp_path / "outcomes.csv"
    code = replay.main(
        [
            "--home",
            str(home),
            "--policy",
            "dual_granularity",
            "--policy",
            "dual_granularity_tiny",
            "--labels",
            str(labels),
            "--csv",
            str(csv_out),
            "--outcomes",
            str(outcomes),
            "--seed",
            "3",
            "--resamples",
            "100",
            "--out",
            str(tmp_path / "report.json"),
        ]
    )
    assert code == 0
    assert "recall labels=1/1" in capsys.readouterr().out
    header = csv_out.read_text(encoding="utf-8").splitlines()
    assert len(header) == 3
    assert header[0].startswith("policy,kind,ceiling,events,replayed")
    assert "context_recall" in header[0]
    outcome_lines = outcomes.read_text(encoding="utf-8").splitlines()
    assert len(outcome_lines) == 3
    assert outcome_lines[0].startswith("policy,ceiling,event_index,event_id")

    bad = tmp_path / "bad-labels.jsonl"
    bad.write_text('{"event": "x", "relevant": []}\n', encoding="utf-8")
    code = replay.main(
        [
            "--home",
            str(home),
            "--labels",
            str(bad),
            "--out",
            str(tmp_path / "bad.json"),
        ]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "relevant" in err


@pytest.mark.asyncio
async def test_the_report_records_provenance_intervals_and_comparisons(
    isolated_runtime: Path, tmp_path: Path
) -> None:
    home = _home(isolated_runtime)
    await _traced(home)
    report = replay.run(
        home,
        ceilings=[0.0001, 0.8],
        out=tmp_path / "report.json",
        seed=5,
        resamples=50,
    )
    assert report["version"] == 2
    provenance = report["provenance"]
    assert provenance["slife2_version"]
    assert provenance["trace_version"] == 1
    assert provenance["policies"]["dual_granularity"]["kind"] == "dual_granularity"
    assert provenance["policies"]["dual_granularity"]["settings"]["ceiling"] == 0.8
    assert len(next(iter(provenance["trace_digests"].values()))) == 64
    assert report["statistics"] == {
        "confidence": 0.95,
        "resamples": 50,
        "seed": 5,
    }
    low, high = report["policies"]
    assert "overflow_rate" in low["intervals"]
    assert low["intervals"]["overflow_rate"] == [0.0, 0.0]
    assert len(report["comparisons"]) == 1
    comparison = report["comparisons"][0]
    assert comparison["events"] == 1
    assert comparison["tokens"]["mean_diff"] < 0
    assert comparison["overflow"]["events"] == 1
    assert comparison["overflow"]["p_value"] == 1.0


@pytest.mark.asyncio
async def test_a_no_headroom_event_reports_the_pool_a_higher_ceiling_cannot_invent(
    isolated_runtime: Path, tmp_path: Path
) -> None:
    home = _home(isolated_runtime)
    config = replace(
        _config_with_window(1000),
        context_config=load_context_config(home / "context.yaml").selecting(
            "messages.live_context", "dual_granularity_tiny"
        ),
    )
    server = build_server(
        config,
        embedder=EMBEDDER,
        ask=Replies('{"keep": {"turn_ids": []}, "recall": {"query": "trump"}}'),
        screen=Screen(),
    )
    async with Client(server) as client:
        await client.call_tool(
            "remember",
            {
                "agent": "jack",
                "messages": [
                    {"role": "user", "content": "trump one"},
                    {"role": "assistant", "content": "1"},
                ],
            },
        )
        await client.call_tool(
            "rebuild",
            {
                "agent": "jack",
                "messages": [SYSTEM, {"role": "user", "content": "trump?"}],
                "state": {"turn_ids": []},
            },
        )
    report = replay.run(
        home,
        policies=["dual_granularity_tiny", "dual_granularity"],
        out=tmp_path / "r.json",
    )
    rows = {row["policy"]: row for row in report["policies"]}
    assert rows["dual_granularity_tiny"]["headroom_none"] == 1
    assert rows["dual_granularity_tiny"]["pool_missing"] == 0
    assert rows["dual_granularity"]["headroom_none"] == 0
    assert rows["dual_granularity"]["pool_missing"] == 1
    assert rows["dual_granularity"]["matches_recorded"] == 0
    assert rows["dual_granularity"]["recalled"]["n"] == 1
    assert rows["dual_granularity"]["recalled"]["max"] == 0
