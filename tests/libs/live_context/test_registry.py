"""The `messages.live_context` registry: sorted kinds, lazy imports, the shipped default."""

from __future__ import annotations

import subprocess
import sys

import pytest

from slife2.libs.live_context import (
    SHIPPED_MESSAGES_KIND,
    build_messages_policy,
    messages_policy_kinds,
    shipped_messages_policy,
)
from slife2.libs.live_context.kinds.dual_granularity import (
    DUAL_GRANULARITY,
    DualGranularityPolicy,
    DualGranularitySettings,
)

pytestmark = pytest.mark.unit


def _fresh_python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", "-X", "utf8", "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_the_kind_package_is_imported_only_when_a_definition_selects_it() -> None:
    """**A home running one kind never imports another kind's package.**

    The registry names kinds by string and imports the package inside the
    builder; importing `slife2.libs.live_context` alone must stay free of any
    `kinds` package.  Asserted in a fresh interpreter, because this one has
    already imported the kind to test it.
    """
    result = _fresh_python(
        "import sys, slife2.libs.live_context as lc; "
        "print(any(m.startswith('slife2.libs.live_context.kinds') for m in sys.modules))"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


def test_the_shipped_kind_is_the_one_the_registry_builds() -> None:
    assert SHIPPED_MESSAGES_KIND == "dual_granularity"
    assert messages_policy_kinds() == ("dual_granularity", "message_granularity")
    assert isinstance(shipped_messages_policy(), DualGranularityPolicy)
    assert shipped_messages_policy().name == DUAL_GRANULARITY.name


def test_a_named_definition_keeps_its_name_over_the_kind() -> None:
    policy = build_messages_policy(
        "dual_granularity_tight", "dual_granularity", DualGranularitySettings(ceiling=0.6)
    )
    assert policy.name == "dual_granularity_tight"
    assert policy.kind == "dual_granularity"
    assert policy.settings.ceiling == 0.6


def test_the_kind_owns_its_tool_descriptors() -> None:
    """Names, descriptions, schemas and helpers come from the policy's `tools()`."""
    from slife2.libs.live_context.contract import tool_for

    policy = shipped_messages_policy()
    select = tool_for(policy, "select")
    trim = tool_for(policy, "trim")
    usage = tool_for(policy, "usage")
    assert select.name == "_context_rebuild"
    assert select.helper == "__context_rebuild_helper"
    assert trim.name == "_context_compact"
    assert trim.helper == "__context_compact_helper"
    assert usage.name == "context_usage"
    assert usage.helper == ""
    assert select.schema["required"] == ["keep", "recall"]
    assert trim.schema == policy.compact_schema()
    assert policy.required_tools() == (
        "_context_rebuild",
        "_context_compact",
        "context_usage",
    )
    assert policy.model_visible_tools() == ("_context_rebuild", "_context_compact")


def test_the_required_autoload_set_is_the_base_plus_the_policy_tools() -> None:
    from slife2.libs.turn.policy import REQUIRED_AUTOLOAD, required_autoload

    policy = shipped_messages_policy()
    required = required_autoload(policy)
    assert required == (*REQUIRED_AUTOLOAD, *policy.required_tools())
    assert "skill_use" in REQUIRED_AUTOLOAD
    assert "_context_rebuild" not in REQUIRED_AUTOLOAD


def test_each_kind_owns_its_settings_class_and_definition_fields() -> None:
    """The kind, not the loader, says what its `context.yaml` definition may write."""
    from slife2.libs.live_context.registry import kind_spec

    spec = kind_spec("dual_granularity")
    settings = spec.settings()
    assert isinstance(settings, DualGranularitySettings)
    assert [field.key for field in spec.fields] == [
        "ceiling",
        "recall_page_limit",
        "min_similarity",
        "keyword_weight",
        "rerank_min_score",
        "compact_at",
    ]
    with pytest.raises(ValueError, match="unknown policy kind 'nope'"):
        kind_spec("nope")


def test_the_message_granularity_kind_owns_its_parameterless_tools_and_fields() -> None:
    """`message_granularity`: two parameterless trigger tools, the shared usage read."""
    from slife2.libs.live_context.contract import tool_for
    from slife2.libs.live_context.kinds.message_granularity import (
        MESSAGE_GRANULARITY,
        MessageGranularityPolicy,
        MessageGranularitySettings,
    )
    from slife2.libs.live_context.registry import kind_runtime, kind_spec

    spec = kind_spec("message_granularity")
    assert isinstance(spec.settings(), MessageGranularitySettings)
    assert [field.key for field in spec.fields] == [
        "ceiling",
        "recall_page_limit",
        "min_similarity",
        "keyword_weight",
        "rerank_min_score",
        "compact_at",
        "preview_chars",
        "header_chars",
        "decision_output",
        "min_preview_chars",
    ]
    policy = build_messages_policy(
        "mg", "message_granularity", MessageGranularitySettings()
    )
    assert isinstance(policy, MessageGranularityPolicy)
    runtime = kind_runtime(policy)
    for name in ("restore", "boundary_call", "trim_call", "apply_tool", "store_rebuild"):
        assert callable(getattr(runtime, name)), name
    select, trim, usage = (
        tool_for(policy, "select"),
        tool_for(policy, "trim"),
        tool_for(policy, "usage"),
    )
    assert (select.name, trim.name, usage.name) == (
        "_context_select",
        "_context_trim",
        "context_usage",
    )
    assert select.helper == "" and trim.helper == ""
    assert select.schema["properties"] == {} and trim.schema["properties"] == {}
    assert policy.required_tools() == (
        "_context_select",
        "_context_trim",
        "context_usage",
    )
    assert policy.model_visible_tools() == ("_context_select", "_context_trim")
    assert MESSAGE_GRANULARITY.kind == "message_granularity"


def test_no_shared_module_or_kind_imports_another_kind_package() -> None:
    """The boundary is an import rule, walked over the source tree.

    `slife2.libs.live_context.contract` and `registry` are the only shared
    names: `registry.py` is the one file that may import a kind package (lazily,
    in its factories), a kind may import only itself, and every other module of
    `slife2` — the shared libs, the plugins, the lab — imports none of them.
    """
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[3] / "slife2"
    kinds_root = root / "libs" / "live_context" / "kinds"
    registry = root / "libs" / "live_context" / "registry.py"
    prefix = "slife2.libs.live_context.kinds."
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        if path == registry:
            continue
        own: str | None = None
        try:
            relative = path.relative_to(kinds_root)
            own = relative.parts[0]
        except ValueError:
            own = None
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            for module in modules:
                if not module.startswith(prefix):
                    continue
                target = module[len(prefix) :].split(".")[0]
                if own is None or target != own:
                    violations.append(f"{path.relative_to(root)} imports {module}")
    assert violations == []
