"""The `messages.live_context` kinds, by name, and the builder a definition goes through.

**A kind is code; a definition is config.**  `context.yaml` names a kind and its
settings; this module is the one place a kind's name becomes an implementation.
Each kind is lazy: the import happens when a definition selects it, so a home
running `dual_granularity` never imports another kind's package and a kind that
is not registered is refused by name, with the known ones listed.

One kind lives in one package under `kinds/`: its policy rules, its decision
schemas and parsing, its tool names and its templates.  Shared code imports this
registry and the contract (`contract.py`), never a kind package directly.
"""

from __future__ import annotations

from collections.abc import Callable

from slife2.libs.live_context.contract import MessagesPolicy, MessagesSettings

_Builder = Callable[[str, MessagesSettings], MessagesPolicy]


def _dual_granularity(name: str, settings: MessagesSettings) -> MessagesPolicy:
    """The shipped kind: turns rebuilt whole, messages compacted from the view."""
    from slife2.libs.live_context.kinds.dual_granularity import DualGranularityPolicy

    return DualGranularityPolicy(name=name, settings=settings)


_KINDS: dict[str, _Builder] = {
    "dual_granularity": _dual_granularity,
}

#: The kind the surface ships with, by `kind:` and by its definition name.
SHIPPED_MESSAGES_KIND = "dual_granularity"


def messages_policy_kinds() -> tuple[str, ...]:
    """The registered `messages.live_context` kinds, sorted — what an unknown kind is refused with."""
    return tuple(sorted(_KINDS))


def build_messages_policy(
    name: str, kind: str, settings: MessagesSettings
) -> MessagesPolicy:
    """One named `messages.live_context` policy definition."""
    builder = _KINDS.get(kind)
    if builder is None:
        known = ", ".join(messages_policy_kinds())
        raise ValueError(
            f"messages.live_context: unknown policy kind {kind!r}; known kinds: {known}"
        )
    return builder(name, settings)


def shipped_messages_policy() -> MessagesPolicy:
    """The surface's shipped definition, for the in-memory base a config with no file gets."""
    return build_messages_policy(
        SHIPPED_MESSAGES_KIND, SHIPPED_MESSAGES_KIND, MessagesSettings()
    )
