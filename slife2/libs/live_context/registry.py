"""The `messages.live_context` kinds, by name, and the builder a definition goes through.

**A kind is code; a definition is config.**  `context.yaml` names a kind and its
settings; this module is the one place a kind's name becomes an implementation.
Each kind is lazy: the import happens when a definition selects it, so a home
running `dual_granularity` never imports another kind's package and a kind that
is not registered is refused by name, with the known ones listed.

One kind lives in one package under `kinds/`: its policy rules, its settings
class and definition fields, its decision schemas and parsing, its tool names
and its templates.  Shared code imports this registry and the contract
(`contract.py`), never a kind package directly.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from slife2.libs.host.section import Field
from slife2.libs.live_context.contract import (
    MessagesPolicy,
    MessagesRuntime,
    MessagesSettings,
)


@dataclass(frozen=True)
class KindSpec:
    """What one kind gives the config surface: its settings, fields, builder and runtime."""

    kind: str
    #: The settings dataclass — called with no arguments, its defaults.
    settings: Callable[[], MessagesSettings]
    #: The fields a definition of this kind may write.
    fields: tuple[Field, ...]
    build: Callable[[str, Any], MessagesPolicy]
    #: The kind's runtime, built for one selected policy definition.
    runtime: Callable[[MessagesPolicy], MessagesRuntime]


def _dual_granularity() -> KindSpec:
    """The shipped kind: turns rebuilt whole, messages compacted from the view."""
    from slife2.libs.live_context.kinds.dual_granularity import DualGranularityPolicy
    from slife2.libs.live_context.kinds.dual_granularity.runtime import DualRuntime
    from slife2.libs.live_context.kinds.dual_granularity.settings import (
        FIELDS,
        DualGranularitySettings,
    )

    return KindSpec(
        kind="dual_granularity",
        settings=DualGranularitySettings,
        fields=FIELDS,
        build=lambda name, settings: DualGranularityPolicy(
            name=name, settings=settings
        ),
        runtime=lambda policy: DualRuntime(policy),  # type: ignore[arg-type]
    )


def _message_granularity() -> KindSpec:
    """The message-unit kind: the live context is a message keep-list."""
    from slife2.libs.live_context.kinds.message_granularity import (
        MessageGranularityPolicy,
    )
    from slife2.libs.live_context.kinds.message_granularity.runtime import (
        MessageGranularityRuntime,
    )
    from slife2.libs.live_context.kinds.message_granularity.settings import (
        FIELDS,
        MessageGranularitySettings,
    )

    return KindSpec(
        kind="message_granularity",
        settings=MessageGranularitySettings,
        fields=FIELDS,
        build=lambda name, settings: MessageGranularityPolicy(
            name=name, settings=settings
        ),
        runtime=lambda policy: MessageGranularityRuntime(policy),  # type: ignore[arg-type]
    )


_KINDS: dict[str, Callable[[], KindSpec]] = {
    "dual_granularity": _dual_granularity,
    "message_granularity": _message_granularity,
}

#: The kind the surface ships with, by `kind:` and by its definition name.
SHIPPED_MESSAGES_KIND = "dual_granularity"


def messages_policy_kinds() -> tuple[str, ...]:
    """The registered `messages.live_context` kinds, sorted — what an unknown kind is refused with."""
    return tuple(sorted(_KINDS))


def kind_spec(kind: str) -> KindSpec:
    """The registered kind *kind*; an unknown one is refused with the known ones."""
    loader = _KINDS.get(kind)
    if loader is None:
        known = ", ".join(messages_policy_kinds())
        raise ValueError(
            f"messages.live_context: unknown policy kind {kind!r}; known kinds: {known}"
        )
    return loader()


def build_messages_policy(
    name: str, kind: str, settings: MessagesSettings
) -> MessagesPolicy:
    """One named `messages.live_context` policy definition."""
    return kind_spec(kind).build(name, settings)


def shipped_messages_policy() -> MessagesPolicy:
    """The surface's shipped definition, for the in-memory base a config with no file gets."""
    spec = kind_spec(SHIPPED_MESSAGES_KIND)
    return spec.build(SHIPPED_MESSAGES_KIND, spec.settings())


def kind_runtime(policy: MessagesPolicy) -> MessagesRuntime:
    """The runtime of the kind *policy* names — the one place a host reaches a kind."""
    return kind_spec(policy.kind).runtime(policy)
