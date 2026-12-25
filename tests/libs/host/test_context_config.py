"""`context.yaml`: a home's named policy definitions, and their selection."""

from __future__ import annotations

from pathlib import Path

import pytest

from slife2.libs.host.config import ConfigError, load, load_cached
from slife2.libs.host.context_config import (
    CONTEXT_CONFIG_NAME,
    ContextConfigError,
    load_context_config,
)
from tests.fakes import A_HOME_CONFIG

pytestmark = pytest.mark.unit

VALID = """\
version: 1
policies:
  dual_granularity:
    kind: dual_granularity
    ceiling: 0.8
  dual_granularity_tight:
    kind: dual_granularity
    ceiling: 0.6
    recall_page_limit: 120
    compact_at: 0.75
trace:
  enabled: true
  path: runtime/context-trace
eval:
  policies: [dual_granularity, dual_granularity_tight]
  ceiling_sweep: [0.5, 0.8]
  out: runtime/report.json
"""


def _write(home: Path, text: str) -> Path:
    path = home / CONTEXT_CONFIG_NAME
    path.write_text(text, encoding="utf-8")
    return path


def test_a_context_file_loads_its_definitions_and_defaults(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    path = _write(home, VALID)
    loaded = load_context_config(path)
    assert loaded.path == path
    assert loaded.policy_names() == ("dual_granularity", "dual_granularity_tight")
    base = loaded.policy_named("dual_granularity")
    tight = loaded.policy_named("dual_granularity_tight")
    assert base.kind == "dual_granularity" and tight.kind == "dual_granularity"
    assert base.settings.ceiling == 0.8
    assert base.settings.recall_page_limit == 80
    assert base.settings.compact_at == 0.9
    assert tight.settings.ceiling == 0.6
    assert tight.settings.recall_page_limit == 120
    assert tight.settings.compact_at == 0.75
    assert loaded.trace.enabled is True
    assert loaded.trace_root(home) == home / "runtime" / "context-trace"
    assert loaded.eval.policies == ("dual_granularity", "dual_granularity_tight")
    assert loaded.eval.ceiling_sweep == (0.5, 0.8)
    assert loaded.eval_out(home) == home / "runtime" / "report.json"


def test_the_defaults_are_trace_off_and_one_dual_granularity(tmp_path: Path) -> None:
    path = tmp_path / CONTEXT_CONFIG_NAME
    path.write_text(
        "policies:\n  dual_granularity:\n    kind: dual_granularity\n", encoding="utf-8"
    )
    loaded = load_context_config(path)
    assert loaded.trace.enabled is False
    assert loaded.eval.policies == ("dual_granularity",)
    assert loaded.eval.ceiling_sweep == ()


def test_an_absent_eval_follows_the_defined_policy_names(tmp_path: Path) -> None:
    """A home naming its only definition something else loads without `eval:`.

    `eval:` is inert unless written; an omitted `eval.policies` falls back to
    the defined names, not a literal `dual_granularity` a renamed policy cannot carry.
    """
    path = tmp_path / CONTEXT_CONFIG_NAME
    path.write_text(
        "policies:\n  tight:\n    kind: dual_granularity\n    ceiling: 0.6\n",
        encoding="utf-8",
    )
    loaded = load_context_config(path)
    assert loaded.eval.policies == ("tight",)
    assert loaded.policy_named("tight").settings.ceiling == 0.6


def test_a_missing_file_names_the_path(tmp_path: Path) -> None:
    path = tmp_path / CONTEXT_CONFIG_NAME
    with pytest.raises(ContextConfigError, match="no context.yaml") as caught:
        load_context_config(path)
    assert str(path) in str(caught.value)


def test_an_unknown_definition_is_refused_naming_the_defined_ones(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path, VALID)
    loaded = load_context_config(path)
    with pytest.raises(ContextConfigError, match="'nope'.*defined: dual_granularity"):
        loaded.policy_named("nope")


@pytest.mark.parametrize(
    "text",
    [
        "unknown: 1\n",
        "version: 2\n",
        "{}\n",
        "policies: {}\n",
        "policies:\n  p:\n    ceiling: 0.8\n",
        "policies:\n  p:\n    kind: nope\n",
        "policies:\n  p:\n    kind: dual_granularity\n    ceiling: high\n",
        "policies:\n  p:\n    kind: dual_granularity\n    ceiling: 2\n",
        "policies:\n  p:\n    kind: dual_granularity\n    ceiling: 0\n",
        "policies:\n  p:\n    kind: dual_granularity\n    recall_page_limit: 0\n",
        "policies:\n  p:\n    kind: dual_granularity\n    min_similarity: 2\n",
        "policies:\n  p:\n    kind: dual_granularity\n    keyword_weight: -1\n",
        "policies:\n  p:\n    kind: dual_granularity\n    rerank_min_score: 2\n",
        "policies:\n  p:\n    kind: dual_granularity\n    compact_at: 2\n",
        "policies:\n  p:\n    kind: dual_granularity\n    compact_at: -0.1\n",
        "policies:\n  p:\n    kind: dual_granularity\n    compact_at: high\n",
        "policies:\n  p:\n    kind: dual_granularity\ntrace:\n  enabled: 'yes'\n",
        "policies:\n  p:\n    kind: dual_granularity\neval:\n  policies: [nope]\n",
        "policies:\n  p:\n    kind: dual_granularity\neval:\n  ceiling_sweep: [0]\n",
    ],
)
def test_a_bad_file_is_refused_with_its_path(tmp_path: Path, text: str) -> None:
    path = _write(tmp_path, text)
    with pytest.raises(ContextConfigError) as caught:
        load_context_config(path)
    assert str(path) in str(caught.value)


def test_load_resolves_the_selected_definition(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "slife2.yaml").write_text(
        A_HOME_CONFIG + "\ncontext:\n  policy: dual_granularity_tight\n",
        encoding="utf-8",
    )
    _write(home, VALID)
    config = load(home / "slife2.yaml")
    assert config.context_policy.name == "dual_granularity_tight"
    assert config.context_policy.settings.ceiling == 0.6
    assert config.context_policy.settings.recall_page_limit == 120


def test_an_undefined_selection_is_refused_at_load(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "slife2.yaml").write_text(
        A_HOME_CONFIG + "\ncontext:\n  policy: nope\n", encoding="utf-8"
    )
    _write(home, VALID)
    with pytest.raises(ConfigError, match="'nope'.*defined: dual_granularity"):
        load(home / "slife2.yaml")


def test_a_home_without_context_yaml_is_refused_at_load(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "slife2.yaml").write_text(A_HOME_CONFIG, encoding="utf-8")
    with pytest.raises(ConfigError, match="no context.yaml"):
        load(home / "slife2.yaml")


def test_editing_context_yaml_reloads_the_config(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    slife2 = home / "slife2.yaml"
    slife2.write_text(A_HOME_CONFIG, encoding="utf-8")
    _write(home, VALID)
    first = load_cached(slife2)
    assert first.context_policy.settings.ceiling == 0.8
    assert load_cached(slife2) is first
    _write(home, VALID.replace("ceiling: 0.8", "ceiling: 0.7"))
    second = load_cached(slife2)
    assert second is not first
    assert second.context_policy.settings.ceiling == 0.7


def test_an_absolute_trace_path_is_kept(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    absolute = tmp_path / "elsewhere"
    path = _write(
        home,
        f"policies:\n  dual_granularity:\n    kind: dual_granularity\ntrace:\n  path: '{absolute.as_posix()}'\n",
    )
    assert load_context_config(path).trace_root(home) == absolute
