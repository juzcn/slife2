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
    assert messages_policy_kinds() == ("dual_granularity",)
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
