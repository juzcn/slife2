"""The `messages.live_context` surface: the policy contract and the registry of kinds.

**One kind, one library package.**  A kind lives under `kinds/<kind>/` and owns
its decision schemas, its parses, its tool names and its message view.  Shared
code imports this package — the contract (`contract.py`) and the registry
(`registry.py`) — never a kind package directly; one kind never imports another.
The registry imports a kind lazily, only when a `context.yaml` definition
selects it.
"""

from __future__ import annotations

from slife2.libs.live_context.contract import MessagesPolicy, MessagesRuntime
from slife2.libs.live_context.registry import (
    SHIPPED_MESSAGES_KIND,
    build_messages_policy,
    kind_runtime,
    messages_policy_kinds,
    shipped_messages_policy,
)

__all__ = [
    "MessagesPolicy",
    "MessagesRuntime",
    "SHIPPED_MESSAGES_KIND",
    "build_messages_policy",
    "kind_runtime",
    "messages_policy_kinds",
    "shipped_messages_policy",
]
