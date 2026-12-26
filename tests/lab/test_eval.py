"""The eval lane: cases through the real turn pipeline, per policy."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from slife2.lab import analysis
from slife2.lab import cases as case_format
from slife2.lab import eval as lab_eval
from slife2.lab.labels import load_labels
from slife2.lab.trace import read_events
from slife2.libs.host.config import default_config
from slife2.libs.host.context_config import load_context_config
from slife2.libs.model.base import Chunk, Stream
from slife2.libs.turn.messages import StreamChatResult, Usage
from tests.fakes import StubEmbedder, plugin_transports

pytestmark = pytest.mark.unit

EMBEDDER = StubEmbedder()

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
  enabled: false
  path: runtime/context-trace
eval:
  policies: [dual_granularity]
  ceiling_sweep: []
  out: runtime/eval-report.json
"""

CASES = """\
version: 1
cases:
  - id: recall-trump
    history:
      - user: "trump one"
        assistant: "answer one"
    context: []
    turns: ["what about trump?"]
    expect:
      contains: ["yes"]
    relevant: [1]
    tags: [recall]
  - id: plain
    turns: ["say yes"]
    expect:
      contains: ["YES"]
"""


def _home(home: Path) -> Path:
    (home / "context.yaml").write_text(LAB_CONFIG, encoding="utf-8")
    return home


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


class AlwaysAnswer:
    """A stateless agent backend: one text, one model call per turn."""

    name = "fake"

    def __init__(self, text: str = "yes 1") -> None:
        self.text = text

    def stream(self, messages: list[Any], tools: list[Any]) -> Stream:
        async def chunks() -> AsyncIterator[Chunk]:
            yield Chunk(text=self.text)

        async def result() -> StreamChatResult:
            return StreamChatResult(
                text=self.text,
                stop_reason="stop",
                usage=Usage(prompt_tokens=10, completion_tokens=2),
            )

        return Stream(chunks=chunks(), result=result())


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


async def _decide(
    agent: str,
    subagent: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    usage: str = "",
) -> str:
    text = "\n".join(str(message.get("content") or "") for message in messages)
    if "trump" in text:
        return '{"keep": {"turn_ids": []}, "recall": {"query": "trump"}}'
    return '{"keep": {"turn_ids": []}, "recall": {}}'


@pytest.mark.asyncio
async def test_the_matrix_measures_success_recall_and_cost(
    isolated_runtime: Path, tmp_path: Path
) -> None:
    home = _home(isolated_runtime)
    cases_path = tmp_path / "cases.yaml"
    cases_path.write_text(CASES, encoding="utf-8")
    config = replace(
        _config_with_window(1000),
        context_config=load_context_config(home / "context.yaml"),
    )
    out = tmp_path / "matrix.json"
    csv_out = tmp_path / "summary.csv"
    rows_out = tmp_path / "rows.csv"
    report = await lab_eval.run(
        home,
        cases_path,
        policies=["dual_granularity", "dual_granularity_tiny"],
        config=config,
        embedder=EMBEDDER,
        ask=_decide,
        screen=Screen(),
        backend=AlwaysAnswer(),
        hub_transports=plugin_transports(config),
        out=out,
        csv_out=csv_out,
        rows_out=rows_out,
        seed=7,
        resamples=200,
    )

    assert report["kind"] == "eval"
    assert report["statistics"]["seed"] == 7
    assert report["provenance"]["cases_file"] == str(cases_path)
    assert len(report["provenance"]["cases_digest"]) == 64
    assert report["provenance"]["policies"]["dual_granularity"]["kind"] == (
        "dual_granularity"
    )
    assert (
        report["provenance"]["policies"]["dual_granularity"]["settings"]["compact_at"]
        == 0.9
    )
    assert [row["policy"] for row in report["aggregates"]] == [
        "dual_granularity",
        "dual_granularity_tiny",
    ]
    by_case_policy = {(row["case"], row["policy"]): row for row in report["rows"]}
    assert len(by_case_policy) == 4
    recall_ok = by_case_policy[("recall-trump", "dual_granularity")]
    recall_none = by_case_policy[("recall-trump", "dual_granularity_tiny")]
    assert recall_ok["status"] == "ok" and recall_ok["success"] is True
    assert recall_ok["context_recall"] == 1.0
    assert recall_none["context_recall"] == 0.0
    assert recall_ok["usage"]["total_tokens"] == 12
    assert recall_ok["iterations"] == 1
    plain = by_case_policy[("plain", "dual_granularity")]
    assert plain["success"] is True and plain["context_recall"] is None

    whole, tiny = report["aggregates"]
    assert whole["success_rate"] == 1.0 and whole["errors"] == 0
    assert whole["context_recall"] == 1.0 and whole["recall_runs"] == 1
    assert tiny["context_recall"] == 0.0
    assert whole["tokens_total"]["total_tokens"] == 24
    assert whole["tokens_mean"]["total_tokens"] == 12.0
    assert whole["intervals"]["success_rate"] == [1.0, 1.0]

    assert len(report["comparisons"]) == 1
    comparison = report["comparisons"][0]
    assert comparison["success"]["events"] == 2
    assert comparison["context_recall"]["mean_diff"] == 1.0
    assert comparison["total_tokens"]["mean_diff"] == 0.0

    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["aggregates"] == report["aggregates"]
    assert csv_out.is_file() and rows_out.is_file()
    assert "context_recall" in csv_out.read_text(encoding="utf-8").splitlines()[0]
    assert len(rows_out.read_text(encoding="utf-8").splitlines()) == 5

    run_dir = Path(report["provenance"]["run_dir"])
    recording = Path(report["provenance"]["recordings"]["dual_granularity"])
    calls = [
        json.loads(line) for line in recording.read_text(encoding="utf-8").splitlines()
    ]
    assert len(calls) == 2
    assert calls[0]["model"] == "fake"
    assert calls[0]["reply"]["text"] == "yes 1"
    assert calls[0]["reply"]["usage"]["prompt_tokens"] == 10
    trace_dir = Path(report["provenance"]["trace_dir"])
    assert any(trace_dir.glob("*.jsonl"))
    labels_path = Path(report["provenance"]["labels"])
    labels = load_labels(labels_path)
    assert len(labels) == 2
    assert labels_path.parent == run_dir
    events = []
    for file in trace_dir.glob("*.jsonl"):
        events.extend(read_events(file))
    assert {event["id"] for event in events} >= set(labels)


def test_cases_load_history_context_and_checks(tmp_path: Path) -> None:
    path = tmp_path / "cases.yaml"
    path.write_text(CASES, encoding="utf-8")
    suite = case_format.load_cases(path)
    assert [case.id for case in suite] == ["recall-trump", "plain"]
    first, second = suite
    assert first.history_ids == (1,)
    assert first.initial_context() == ()
    assert first.context == ()
    assert first.relevant == (1,)
    assert first.tags == ("recall",)
    assert second.initial_context() == ()
    assert second.context is None
    assert case_format.evaluate_expectation(first.expect, "YES, it is 1") == (
        True,
        [],
    )
    ok, failed = case_format.evaluate_expectation(first.expect, "no")
    assert not ok and failed == ["missing 'yes'"]


def test_a_bad_case_file_is_refused_naming_the_place(tmp_path: Path) -> None:
    path = tmp_path / "cases.yaml"
    bad = """\
version: 1
cases:
  - id: one
    turns: ["go"]
    expect:
      contains: ["x"]
      extra: 1
"""
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(case_format.CaseError, match="unknown key"):
        case_format.load_cases(path)
    path.write_text(
        """\
version: 1
cases:
  - id: one
    history:
      - user: "q"
        assistant: "a"
    context: [2]
    turns: ["go"]
    expect:
      contains: ["x"]
""",
        encoding="utf-8",
    )
    with pytest.raises(case_format.CaseError, match="not in the 1-turn history"):
        case_format.load_cases(path)
    path.write_text(
        """\
version: 1
cases:
  - id: one
    turns: ["go"]
    expect:
      regex: "["
""",
        encoding="utf-8",
    )
    with pytest.raises(case_format.CaseError, match="regex"):
        case_format.load_cases(path)


def test_analysis_reports_paired_intervals_and_ranking_metrics() -> None:
    interval = analysis.bootstrap_interval(
        [0.0, 0.0, 1.0, 1.0], confidence=0.95, resamples=200, seed=3
    )
    assert interval == [0.0, 1.0]
    assert analysis.bootstrap_interval([], resamples=10) is None

    binary = analysis.paired_binary(
        [True, True, False, False], [False, False, False, False]
    )
    assert binary["a_only"] == 2 and binary["b_only"] == 0
    assert binary["p_value"] == 0.5

    paired = analysis.paired_continuous([10.0, 20.0, 30.0], [8.0, 18.0, 28.0])
    assert paired["mean_diff"] == 2.0
    assert paired["events"] == 3
    assert paired["p_value"] < 0.5

    assert analysis.recall_at([3, 1, 2], [1, 2], 1) == 0.0
    assert analysis.recall_at([1, 3, 2], [1, 2], 1) == 0.5
    assert analysis.recall_at([3, 1, 2], [1, 2], 3) == 1.0
    assert analysis.mrr([3, 1], [1]) == 0.5
    assert analysis.ndcg_at([1, 2], [1], 2) == 1.0
    metrics = analysis.ranking_metrics([3, 1, 2], [1, 2])
    assert metrics["recall_at"]["1"] == 0.0
    assert metrics["recall_at"]["3"] == 1.0
    assert metrics["mrr"] == 0.5


@pytest.mark.asyncio
async def test_a_case_keeps_its_history_in_hand_by_default(
    isolated_runtime: Path, tmp_path: Path
) -> None:
    home = _home(isolated_runtime)
    path = tmp_path / "cases.yaml"
    path.write_text(
        """\
version: 1
cases:
  - id: continue
    history:
      - user: "trump one"
        assistant: "answer one"
    turns: ["hello"]
    expect:
      contains: ["yes"]
    relevant: [1]
""",
        encoding="utf-8",
    )
    config = replace(
        _config_with_window(1000),
        context_config=load_context_config(home / "context.yaml"),
    )

    async def keep_history(
        agent: str,
        subagent: str,
        model: str,
        messages: list[dict[str, Any]],
        *,
        usage: str = "",
    ) -> str:
        return '{"keep": {"turn_ids": [1]}, "recall": {}}'

    report = await lab_eval.run(
        home,
        path,
        policies=["dual_granularity"],
        config=config,
        embedder=EMBEDDER,
        ask=keep_history,
        backend=AlwaysAnswer(),
        hub_transports=plugin_transports(config),
        out=tmp_path / "matrix.json",
    )
    row = report["rows"][0]
    assert row["success"] is True
    assert row["context_recall"] == 1.0
    assert 1 in row["final_context"]
    assert row["rebuilds"] == 1


def test_main_refuses_a_missing_case_file(
    isolated_runtime: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _home(isolated_runtime)
    code = lab_eval.main(
        [
            "--home",
            str(isolated_runtime),
            "--cases",
            str(tmp_path / "missing.yaml"),
            "--no-start",
        ]
    )
    assert code == 2
    assert "no cases file" in capsys.readouterr().err
