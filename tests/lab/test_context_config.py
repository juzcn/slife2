"""`context.yaml`: the dev-checkout research config and its gate."""

from __future__ import annotations

from pathlib import Path

import pytest

from slife2.lab.context_config import (
    LAB_CONFIG_NAME,
    LabConfig,
    LabConfigError,
    lab_for_call,
    lab_for_home,
    load_lab_config,
)
from slife2.libs.host.paths import in_home

pytestmark = pytest.mark.unit

VALID = """\
version: 1
context:
  policy: whole_turn
  ceiling: 0.5
trace:
  enabled: true
  path: runtime/context-trace
eval:
  policies: [whole_turn]
  ceiling_sweep: [0.4, 0.8]
  out: runtime/report.json
"""


def _checkout(root: Path) -> Path:
    """*root* made a development checkout by the existing detection's marker."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "slife2"\n', encoding="utf-8"
    )
    return root


def _write(root: Path, text: str) -> Path:
    path = root / LAB_CONFIG_NAME
    path.write_text(text, encoding="utf-8")
    return path


def test_a_checkout_home_reads_the_research_config(tmp_path: Path) -> None:
    root = _checkout(tmp_path / "checkout")
    _write(root, VALID)
    found = lab_for_home(root)
    assert isinstance(found, LabConfig)
    assert found.path == root / LAB_CONFIG_NAME
    assert found.context is not None
    assert found.context.ceiling == 0.5
    assert found.context.policy == "whole_turn"
    assert found.trace.enabled is True
    assert found.trace_root(root) == root / "runtime" / "context-trace"
    assert found.eval.policies == ("whole_turn",)
    assert found.eval.ceiling_sweep == (0.4, 0.8)
    assert found.eval_out(root) == root / "runtime" / "report.json"


def test_a_home_that_is_not_a_checkout_never_reads_it(tmp_path: Path) -> None:
    """The gate is the existing development detection, and it is checked first."""
    root = tmp_path / "production"
    root.mkdir()
    _write(root, "not: [a valid config")
    assert lab_for_home(root) is None


def test_an_absent_file_is_no_lab_config(tmp_path: Path) -> None:
    assert lab_for_home(_checkout(tmp_path / "checkout")) is None


def test_the_call_gate_is_the_callers_home(tmp_path: Path) -> None:
    checkout = _checkout(tmp_path / "checkout")
    _write(checkout, VALID)
    other = tmp_path / "home"
    other.mkdir()
    _write(other, VALID)
    with in_home(checkout):
        assert lab_for_call() is not None
    with in_home(other):
        assert lab_for_call() is None
    assert lab_for_call() is None


def test_an_empty_file_is_defaults(tmp_path: Path) -> None:
    path = tmp_path / LAB_CONFIG_NAME
    path.write_text("{}\n", encoding="utf-8")
    config = load_lab_config(path)
    assert config.context is None
    assert config.trace.enabled is True
    assert config.eval.policies == ("whole_turn",)
    assert config.eval.ceiling_sweep == ()


def test_the_context_section_defaults_like_the_shipped_one(tmp_path: Path) -> None:
    root = _checkout(tmp_path / "checkout")
    _write(root, "context:\n  ceiling: 0.5\n")
    found = lab_for_home(root)
    assert found is not None and found.context is not None
    assert found.context.ceiling == 0.5
    assert found.context.recall_page_limit == 80
    assert found.context.rerank_min_score == 0.3
    assert found.context.policy == "whole_turn"


@pytest.mark.parametrize(
    "text",
    [
        "unknown: 1\n",
        "version: 2\n",
        "context:\n  ceiling: 2\n",
        "context:\n  policy: nope\n",
        "eval:\n  policies: [nope]\n",
        "eval:\n  ceiling_sweep: [0]\n",
        "trace:\n  enabled: 'yes'\n",
    ],
)
def test_a_bad_file_is_refused_with_its_path(tmp_path: Path, text: str) -> None:
    root = _checkout(tmp_path / "checkout")
    path = _write(root, text)
    with pytest.raises(LabConfigError) as caught:
        lab_for_home(root)
    assert str(path) in str(caught.value)


def test_an_edited_file_is_reloaded(tmp_path: Path) -> None:
    root = _checkout(tmp_path / "checkout")
    _write(root, VALID)
    first = lab_for_home(root)
    _write(root, VALID.replace("ceiling: 0.5", "ceiling: 0.4"))
    second = lab_for_home(root)
    assert first is not None and second is not None
    assert second is not first
    assert second.context is not None and second.context.ceiling == 0.4


def test_an_absolute_trace_path_is_kept(tmp_path: Path) -> None:
    root = _checkout(tmp_path / "checkout")
    absolute = tmp_path / "elsewhere"
    _write(root, f"trace:\n  path: '{absolute.as_posix()}'\n")
    found = lab_for_home(root)
    assert found is not None
    assert found.trace_root(root) == absolute
