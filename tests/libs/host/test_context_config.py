"""`context.yaml`: a home's context surfaces, each with its own selected policy."""

from __future__ import annotations

from pathlib import Path

import pytest

from slife2.libs.host.config import ConfigError, load, load_cached
from slife2.libs.host.context_config import (
    CONTEXT_CONFIG_NAME,
    ContextConfigError,
    load_context_config,
)
from slife2.libs.turn.policy import (
    DEFAULT_TOOL_LOAD,
    DEFAULT_TOOL_RESULT_BYTES,
    MIN_TOOL_RESULT_BYTES,
    required_autoload,
)
from tests.fakes import A_HOME_CONFIG

pytestmark = pytest.mark.unit

MINIMAL = """\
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
"""

VALID = """\
version: 2
tool_schema:
  tool_load:
    policy: default
    policies:
      default:
        kind: autoload_unload
        threshold: 50
messages:
  tool_result:
    policy: head
    policies:
      head:
        kind: keep_head_dump
        bytes: 4096
  live_context:
    policy: dual_granularity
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


def test_a_context_file_loads_its_surfaces_and_defaults(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    path = _write(home, VALID)
    loaded = load_context_config(path)
    assert loaded.path == path
    assert sorted(loaded.surfaces) == [
        "messages.live_context",
        "messages.tool_result",
        "tool_schema.tool_load",
    ]
    assert loaded.tool_load_policy().name == "default"
    assert loaded.tool_load_policy().kind == "autoload_unload"
    assert loaded.tool_load_policy().settings.threshold == 50
    assert loaded.tool_load_policy().settings.autoload == required_autoload(
        loaded.messages_policy()
    )
    assert loaded.tool_result_policy().name == "head"
    assert loaded.tool_result_policy().kind == "keep_head_dump"
    assert loaded.tool_result_policy().settings.bytes == 4096
    assert loaded.messages_names() == ("dual_granularity", "dual_granularity_tight")
    base = loaded.messages_named("dual_granularity")
    tight = loaded.messages_named("dual_granularity_tight")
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


def test_the_defaults_are_one_policy_per_surface(tmp_path: Path) -> None:
    path = _write(tmp_path, MINIMAL)
    loaded = load_context_config(path)
    assert loaded.tool_load_policy().settings.threshold == DEFAULT_TOOL_LOAD
    assert loaded.tool_load_policy().settings.autoload == required_autoload(
        loaded.messages_policy()
    )
    assert loaded.tool_result_policy().settings.bytes == DEFAULT_TOOL_RESULT_BYTES
    assert loaded.messages_policy().name == "dual_granularity"
    assert loaded.trace.enabled is False
    assert loaded.eval.policies == ("dual_granularity",)
    assert loaded.eval.ceiling_sweep == ()


def test_an_absent_eval_follows_the_defined_message_names(tmp_path: Path) -> None:
    """A home naming its only live_context policy something else loads without `eval:`."""
    path = _write(
        tmp_path,
        MINIMAL.replace(
            "  live_context:\n    policy: dual_granularity\n    policies:\n"
            "      dual_granularity:\n        kind: dual_granularity\n",
            "  live_context:\n    policy: tight\n    policies:\n"
            "      tight:\n        kind: dual_granularity\n        ceiling: 0.6\n",
        ),
    )
    loaded = load_context_config(path)
    assert loaded.eval.policies == ("tight",)
    assert loaded.messages_named("tight").settings.ceiling == 0.6


def test_a_missing_file_names_the_path(tmp_path: Path) -> None:
    path = tmp_path / CONTEXT_CONFIG_NAME
    with pytest.raises(ContextConfigError, match="no context.yaml") as caught:
        load_context_config(path)
    assert str(path) in str(caught.value)


def test_an_unknown_message_policy_is_refused_naming_the_defined_ones(
    tmp_path: Path,
) -> None:
    loaded = load_context_config(_write(tmp_path, VALID))
    with pytest.raises(ContextConfigError, match="'nope'.*defined: dual_granularity"):
        loaded.messages_named("nope")


@pytest.mark.parametrize(
    "text",
    [
        MINIMAL.replace("version: 2", "version: 1"),
        MINIMAL.replace("version: 2\n", "version: 2\nunknown: 1\n"),
        "version: 2\nmessages:\n  tool_result:\n    policy: keep_head_dump\n"
        "    policies:\n      keep_head_dump:\n        kind: keep_head_dump\n",
        MINIMAL.replace("tool_schema:\n", "tool_schema:\n  nope: {}\n"),
        MINIMAL.replace(
            "messages:\n  tool_result:\n    policy: keep_head_dump\n"
            "    policies:\n      keep_head_dump:\n        kind: keep_head_dump\n",
            "messages:\n",
        ),
        MINIMAL.replace(
            "messages:\n  tool_result:\n    policy: keep_head_dump\n"
            "    policies:\n      keep_head_dump:\n        kind: keep_head_dump\n",
            "messages:\n  nope: {}\n",
        ),
        MINIMAL.replace(
            "  tool_result:\n    policy: keep_head_dump\n    policies:\n"
            "      keep_head_dump:\n        kind: keep_head_dump\n",
            "",
        ),
        MINIMAL.replace(
            "    policies:\n      default:\n        kind: autoload_unload\n",
            "    policies: {}\n",
        ),
        MINIMAL.replace(
            "    policy: default\n    policies:\n      default:\n"
            "        kind: autoload_unload\n",
            "    policy: nope\n    policies:\n      default:\n"
            "        kind: autoload_unload\n",
        ),
        MINIMAL.replace("kind: autoload_unload", "kind: nope"),
        MINIMAL.replace("kind: keep_head_dump", "kind: nope"),
        MINIMAL.replace("kind: dual_granularity", "kind: nope"),
        MINIMAL.replace(
            "        kind: autoload_unload\n",
            "        kind: autoload_unload\n        threshold: 0\n",
        ),
        MINIMAL.replace(
            "        kind: keep_head_dump\n",
            f"        kind: keep_head_dump\n        bytes: {MIN_TOOL_RESULT_BYTES - 1}\n",
        ),
        MINIMAL.replace(
            "        kind: keep_head_dump\n",
            f"        kind: keep_head_tail_dump\n        bytes: {MIN_TOOL_RESULT_BYTES - 1}\n",
        ),
        MINIMAL.replace(
            "        kind: keep_head_dump\n",
            "        kind: keep_head_dump\n        tokens: 8000\n",
        ),
        MINIMAL.replace(
            "        kind: dual_granularity\n",
            "        kind: dual_granularity\n        ceiling: 2\n",
        ),
        MINIMAL.replace(
            "        kind: dual_granularity\n",
            "        kind: dual_granularity\n        compact_at: -0.1\n",
        ),
        MINIMAL + "trace:\n  enabled: 'yes'\n",
        MINIMAL + "eval:\n  policies: [nope]\n",
        MINIMAL + "eval:\n  ceiling_sweep: [0]\n",
    ],
)
def test_a_bad_file_is_refused_with_its_path(tmp_path: Path, text: str) -> None:
    path = _write(tmp_path, text)
    with pytest.raises(ContextConfigError) as caught:
        load_context_config(path)
    assert str(path) in str(caught.value)


def test_the_load_policy_defaults_to_the_required_names(tmp_path: Path) -> None:
    """Without a list, the shipped default is the required set — no tools of ours.

    `tool_schema.tool_load.autoload` names the tools that start in the model's
    list, and a plugin's tools are not there by default.  What must be there is
    the set the system works by; a config that leaves one out is refused here
    rather than at the first turn whose harness pair names a tool the request
    does not declare.
    """
    loaded = load_context_config(_write(tmp_path, MINIMAL))
    required = required_autoload(loaded.messages_policy())
    assert loaded.tool_load_policy().settings.autoload == required

    mine = (*required, "turn_read", "serper__search")
    listed = "".join(f"        - {name}\n" for name in mine)
    loaded = load_context_config(
        _write(
            tmp_path,
            MINIMAL.replace(
                "        kind: autoload_unload\n",
                "        kind: autoload_unload\n        autoload:\n" + listed,
            ),
        )
    )
    assert loaded.tool_load_policy().settings.autoload == mine

    path = _write(
        tmp_path,
        MINIMAL.replace(
            "        kind: autoload_unload\n",
            "        kind: autoload_unload\n        autoload:\n        - turn_read\n",
        ),
    )
    with pytest.raises(ContextConfigError, match="missing .*tool_search"):
        load_context_config(path)

    path = _write(
        tmp_path,
        MINIMAL.replace(
            "        kind: autoload_unload\n",
            "        kind: autoload_unload\n        autoload:\n        - ''\n",
        ),
    )
    with pytest.raises(ContextConfigError, match="cannot be blank"):
        load_context_config(path)


def test_the_result_policy_rounds_its_bytes_and_refuses_old_spellings(
    tmp_path: Path,
) -> None:
    loaded = load_context_config(_write(tmp_path, MINIMAL))
    assert loaded.tool_result_policy().settings.bytes == DEFAULT_TOOL_RESULT_BYTES

    at_floor = MINIMAL.replace(
        "        kind: keep_head_dump\n",
        f"        kind: keep_head_dump\n        bytes: {MIN_TOOL_RESULT_BYTES}\n",
    )
    assert (
        load_context_config(_write(tmp_path, at_floor))
        .tool_result_policy()
        .settings.bytes
        == MIN_TOOL_RESULT_BYTES
    )
    old = _write(
        tmp_path,
        MINIMAL.replace(
            "        kind: keep_head_dump\n",
            "        kind: keep_head_dump\n        tokens: 8000\n",
        ),
    )
    with pytest.raises(ContextConfigError, match="is now `bytes`"):
        load_context_config(old)


def test_the_head_tail_tool_result_kind_loads_and_selects(tmp_path: Path) -> None:
    text = MINIMAL.replace(
        "  tool_result:\n    policy: keep_head_dump\n    policies:\n"
        "      keep_head_dump:\n        kind: keep_head_dump\n",
        "  tool_result:\n    policy: head_tail\n    policies:\n"
        "      head_tail:\n        kind: keep_head_tail_dump\n        bytes: 8192\n",
    )
    loaded = load_context_config(_write(tmp_path, text))
    policy = loaded.tool_result_policy()
    assert policy.name == "head_tail"
    assert policy.kind == "keep_head_tail_dump"
    assert policy.settings.bytes == 8192


def test_load_resolves_the_selected_message_policy(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "slife2.yaml").write_text(A_HOME_CONFIG, encoding="utf-8")
    _write(
        home,
        VALID.replace(
            "    policy: dual_granularity\n", "    policy: dual_granularity_tight\n"
        ),
    )
    config = load(home / "slife2.yaml")
    assert config.messages_policy.name == "dual_granularity_tight"
    assert config.messages_policy.settings.ceiling == 0.6
    assert config.messages_policy.settings.recall_page_limit == 120
    assert config.tool_load_policy.name == "default"
    assert config.tool_load_policy.settings.threshold == 50
    assert config.tool_result_policy.name == "head"
    assert config.tool_result_policy.settings.bytes == 4096


def test_an_undefined_selection_is_refused_at_load(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "slife2.yaml").write_text(A_HOME_CONFIG, encoding="utf-8")
    _write(home, VALID.replace("    policy: dual_granularity\n", "    policy: nope\n"))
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
    assert first.messages_policy.settings.ceiling == 0.8
    assert load_cached(slife2) is first
    _write(home, VALID.replace("ceiling: 0.8", "ceiling: 0.7"))
    second = load_cached(slife2)
    assert second is not first
    assert second.messages_policy.settings.ceiling == 0.7


def test_an_absolute_trace_path_is_kept(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    absolute = tmp_path / "elsewhere"
    path = _write(
        home,
        MINIMAL + f"trace:\n  path: '{absolute.as_posix()}'\n",
    )
    assert load_context_config(path).trace_root(home) == absolute


def test_switching_to_message_granularity_changes_the_required_autoload(
    tmp_path: Path,
) -> None:
    """The selected kind decides which harness tools `autoload` must hold.

    A home selecting `message_granularity` keeps its two parameterless tools
    (`_context_select`, `_context_trim`) and `context_usage`, and drops the
    dual names; an `autoload` still listing the dual pair is refused naming the
    missing ones.  The kind's own definition fields are parsed and defaulted.
    """
    mg = """\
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
    policy: message_granularity
    policies:
      message_granularity:
        kind: message_granularity
        ceiling: 0.7
        preview_chars: 400
"""
    loaded = load_context_config(_write(tmp_path, mg))
    policy = loaded.messages_policy()
    assert policy.kind == "message_granularity"
    assert policy.settings.ceiling == 0.7
    assert policy.settings.preview_chars == 400
    assert policy.settings.decision_output == 1024
    autoload = loaded.tool_load_policy().settings.autoload
    assert autoload == required_autoload(policy)
    assert "_context_select" in autoload and "_context_trim" in autoload
    assert "_context_rebuild" not in autoload and "_context_compact" not in autoload

    names = [
        name
        for name in required_autoload(policy)
        if name not in ("_context_select", "_context_trim")
    ]
    names.extend(["_context_rebuild", "_context_compact"])
    listed = "".join(f"        - {name}\n" for name in names)
    stale = mg.replace(
        "        kind: autoload_unload\n",
        "        kind: autoload_unload\n        autoload:\n" + listed,
    )
    with pytest.raises(ContextConfigError, match="missing .*_context_select"):
        load_context_config(_write(tmp_path, stale))
