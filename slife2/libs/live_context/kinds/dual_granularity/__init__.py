"""The `dual_granularity` live-context kind: turns rebuilt whole, messages compacted from the view."""

from __future__ import annotations

from slife2.libs.live_context.kinds.dual_granularity.policy import (
    DUAL_GRANULARITY,
    DualGranularityPolicy,
)
from slife2.libs.live_context.kinds.dual_granularity.settings import (
    DualGranularitySettings,
)

__all__ = ["DUAL_GRANULARITY", "DualGranularityPolicy", "DualGranularitySettings"]
