"""The mechanical half of tool surfaces: `tool_schema.tool_load` and `messages.tool_result`.

**There is no overall context policy: context engineering is a tree of
surfaces, and each surface independently owns its selectable policies.**
`context.yaml` (a home file beside `slife2.yaml`,
`slife2.libs.host.context_config`) is laid out as that tree.  Today:

* `tool_schema` holds `tool_load`, which decides which tool schemas the model
  holds and the cap (`tool_load_policy`); its shipped kind is
  `autoload_unload` — the names that start loaded, and the least-recently-used
  eviction and model unload past `threshold`.
* `messages.tool_result` decides how an oversized tool result enters the
  conversation; its kinds are `keep_head_dump` — the head of the output and the
  file the whole of it was dumped to — and `keep_head_tail_dump`, which splits
  the window between the head and the tail and omits the middle, with the same
  dump address.  The shipped file selects `keep_head_tail_dump`.

`messages.live_context` — what conversation the model is sent — lives in its
own package, `slife2.libs.live_context`, where one kind is one library package
under `kinds/` and the registry is `slife2.libs.live_context.registry`.  A
definition of that surface may be defined more than once with different
parameters; the same is true of the surfaces here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from slife2.libs.harness import dumps
from slife2.libs.live_context.contract import MessagesPolicy

#: How many function tools the model's list may hold before the least recently
#: used are evicted.  The number came from watching a real tool set; nothing
#: about slife2 is a reason to differ.
DEFAULT_TOOL_LOAD = 100

#: The tools every configuration starts with in the model's list, **and the one
#: part of `tool_schema.tool_load.autoload` that is not the operator's choice**.
#: The selected `messages.live_context` policy adds its own required tools on
#: top (`required_autoload`, `MessagesPolicy.required_tools()`).
#:
#: Each is here because something *else* refers to it by name, or because a model
#: without it cannot reach what it can see — so a list without one would not be
#: a smaller list, it would be a broken one:
#:
#: * `tool_search` and `func_tool_load` are how a model reaches anything that is
#:   not already in front of it.  A model that has quietly lost them has no way
#:   to find the rest, which is the failure SDD §7.1 is built around.
#: * `tool_list` is the other way to reach the rest: what is installed, in
#:   pages, with no words needed.
#: * `func_tool_unload` is the model's own way to take tools out of its list.
#: * `_check_new_input` is written into conversations as a tool pair — a request
#:   that omitted it is a 400 the model could not have avoided.
#: * `skill_use` reads the playbooks every session is meant to reach for.
#: * `check_async` and `cancel_async` are the only tools that can use the task id
#:   an `_async` call returns.
#:
#: **Spelled here rather than imported from the skills plugin**, because this
#: module is a library and `slife2.plugins.skills.playbooks` is a plugin.  The
#: two spellings are held together by `tests/libs/host/test_config.py`; the hub
#: reads the list itself from the store (`ToolStore.autoload`), and refuses an
#: unload of any name on it, so the tools that start loaded, the tools the
#: budget may not evict and the tools the model may not unload are one list.
REQUIRED_AUTOLOAD: tuple[str, ...] = (
    "tool_search",
    "tool_list",
    "func_tool_load",
    "func_tool_unload",
    "_check_new_input",
    "skill_use",
    "check_async",
    "cancel_async",
)


def required_autoload(policy: MessagesPolicy) -> tuple[str, ...]:
    """The names `tool_schema.tool_load.autoload` must keep for this policy.

    The base set every configuration needs, followed by the selected
    `messages.live_context` policy's own required tools — so changing the
    policy changes which tool names the configuration has to hold.
    """
    return (*REQUIRED_AUTOLOAD, *policy.required_tools())


@dataclass(frozen=True)
class ToolLoadSettings:
    """The `tool_schema.tool_load` policy's parameters.

    **A cap, because the list goes out with every request.**  The tools the model
    has loaded are re-sent on every model call, so an unbounded loaded set is an
    unbounded prompt — and the thing that makes the bound bearable is that being
    evicted costs a `tool_search` and a `func_tool_load`, not a capability.

    **`autoload` is the list that starts loaded and is never evicted.**  It is a
    list of *tool names*, as the model calls them (`turn_read`, or
    `serper__search` for somebody else's server).  Everything not named here is
    discoverable by `tool_search` and callable once found, and is a candidate for
    the budget.  Taking a name off the list does not unload it: the loaded set
    is the model's once the list has seeded it.

    The names in `REQUIRED_AUTOLOAD` must be present: a configuration that leaves
    one out fails the start rather than quietly producing a model that cannot
    manage its own list.  The operator's own entries are added to those; the
    shipped `context.yaml` names the working set this machine's agent uses every
    session.
    """

    threshold: int = DEFAULT_TOOL_LOAD
    autoload: tuple[str, ...] = REQUIRED_AUTOLOAD


class ToolLoadPolicy(Protocol):
    """What a `tool_schema.tool_load` policy carries: its name, kind and settings."""

    @property
    def name(self) -> str:
        """The definition's name, as `tool_load.policy` spells it."""
        ...

    @property
    def kind(self) -> str:
        """The implementation's name, as `kind:` in a definition spells it."""
        ...

    @property
    def settings(self) -> ToolLoadSettings:
        """The definition's parameters."""
        ...


@dataclass(frozen=True)
class AutoloadUnloadPolicy:
    """The shipped tool-load kind: autoload names, then unload past the cap.

    A tool starts loaded when its name is in `autoload`; past `threshold` the
    least recently used are evicted by a load, and `func_tool_unload` is the
    model's own unload.  The names in `autoload` are neither evicted nor
    unloadable.
    """

    name: str = "default"
    settings: ToolLoadSettings = field(default_factory=ToolLoadSettings)

    @property
    def kind(self) -> str:
        return "autoload_unload"


#: Production's shipped `tool_load` definition.
AUTOLOAD_UNLOAD = AutoloadUnloadPolicy()

#: How much of one tool result a model is handed, **in UTF-8 bytes**.  One
#: number for both sides: the harness spends it on the head it carries for a
#: result too large for the conversation, and the tools that hand text back —
#: the cabinet's readers and `dump_read`/`dump_grep` — cap themselves with it.
#: Two numbers would be two answers to "how much fits", and the failure is a
#: loop with this system's machinery at both ends.
#:
#: **A size bound, not a token accounting.**  The context rebuild's `ceiling` is
#: the token guard; this is the per-result cap that keeps one output from
#: carrying a conversation on its own.  Bytes are the unit because they need no
#: vocabulary, cost one expression to measure, and track text volume across
#: scripts (a CJK character is three bytes where an ASCII one is one).
DEFAULT_TOOL_RESULT_BYTES = 32_768

#: The smallest window that can hold the *address* and still show a head.  The
#: marker and the sentence that says where the rest is — about 400 bytes for a
#: long provider call id and the home-relative path — cannot give a model a
#: readable head below 2 KiB.
MIN_TOOL_RESULT_BYTES = 2_048


@dataclass(frozen=True)
class ToolResultSettings:
    """The `messages.tool_result` policy's parameters.

    **This is a bound on what enters a context, and not a judgement about what a
    tool returned.**  Whether an output is the right length is the tool
    designer's business; what the harness owns is the context that has to carry
    it and the whole of what was returned, and the two are answered separately —
    the whole is kept where there is a cabinet (a dump) and over the bound the
    model is handed a fixed window of it (its head, or its head and tail) with
    the call id that reads the rest.  An agent task writes no dumps and records
    no messages, so its over-size result is cut instead, with a marker that
    promises no file (§5.2.4).

    There is deliberately no "off".  A window with no bound is the whole output,
    which is the thing this exists to prevent.
    """

    bytes: int = DEFAULT_TOOL_RESULT_BYTES


class ToolResultPolicy(Protocol):
    """What a `messages.tool_result` policy carries: its name, kind and settings.

    The policy also owns the **fitting** of an oversized result: given the
    call's id, the whole output, the dump's path and size, and the byte budget,
    it answers what the conversation carries.  Both shipped kinds keep the
    address and the dump; they differ only in which part of the output they
    keep inside the budget.
    """

    @property
    def name(self) -> str:
        """The definition's name, as `messages.tool_result`'s `policy` spells it."""
        ...

    @property
    def kind(self) -> str:
        """The implementation's name, as `kind:` in a definition spells it."""
        ...

    @property
    def settings(self) -> ToolResultSettings:
        """The definition's parameters."""
        ...

    def fit(self, *, call: str, text: str, where: str, size: int, budget: int) -> str:
        """What the conversation carries for an over-budget result and its dump."""
        ...


@dataclass(frozen=True)
class KeepHeadDumpPolicy:
    """The shipped tool-result kind: keep the head, truncate, dump the whole.

    An output over `bytes` is dumped whole to the cabinet and the conversation
    carries its head plus the `[DUMP:…]` address (`slife2.libs.harness.dumps`).
    """

    name: str = "keep_head_dump"
    settings: ToolResultSettings = field(default_factory=ToolResultSettings)

    @property
    def kind(self) -> str:
        return "keep_head_dump"

    def fit(self, *, call: str, text: str, where: str, size: int, budget: int) -> str:
        return dumps.window(call=call, text=text, where=where, size=size, budget=budget)


@dataclass(frozen=True)
class KeepHeadTailDumpPolicy:
    """The head-and-tail tool-result kind: keep both ends, omit the middle.

    The same bound, dump and `[DUMP:…]` address as `keep_head_dump`; the
    conversation's bytes are split between the output's head and tail, and a
    bracketed sentence says how many characters were omitted between them.
    """

    name: str = "keep_head_tail_dump"
    settings: ToolResultSettings = field(default_factory=ToolResultSettings)

    @property
    def kind(self) -> str:
        return "keep_head_tail_dump"

    def fit(self, *, call: str, text: str, where: str, size: int, budget: int) -> str:
        return dumps.head_tail(
            call=call, text=text, where=where, size=size, budget=budget
        )


#: The head-only `tool_result` definition, kept selectable beside the shipped one.
KEEP_HEAD_DUMP = KeepHeadDumpPolicy()

#: Production's shipped `tool_result` definition (the head and tail).
KEEP_HEAD_TAIL_DUMP = KeepHeadTailDumpPolicy()

#: Every policy kind a `messages.live_context` definition may name, by its `kind:`.



#: Every policy kind a `tool_load` definition may name.
TOOL_LOAD_POLICY_KINDS: dict[str, Callable[[str, ToolLoadSettings], ToolLoadPolicy]] = {
    AUTOLOAD_UNLOAD.kind: AutoloadUnloadPolicy,
}

#: Every policy kind a `tool_result` definition may name.
TOOL_RESULT_POLICY_KINDS: dict[
    str, Callable[[str, ToolResultSettings], ToolResultPolicy]
] = {
    KEEP_HEAD_DUMP.kind: KeepHeadDumpPolicy,
    KEEP_HEAD_TAIL_DUMP.kind: KeepHeadTailDumpPolicy,
}


def _build(
    surface: str,
    kinds: Mapping[str, Callable[[str, Any], Any]],
    name: str,
    kind: str,
    settings: Any,
) -> Any:
    """One named definition on *surface*: *name* over the *kind* implementation."""
    builder = kinds.get(kind)
    if builder is None:
        known = ", ".join(sorted(kinds))
        raise ValueError(
            f"{surface}: unknown policy kind {kind!r}; known kinds: {known}"
        )
    return builder(name, settings)






def tool_load_policy_kinds() -> tuple[str, ...]:
    """The registered `tool_load` kinds, sorted."""
    return tuple(sorted(TOOL_LOAD_POLICY_KINDS))


def tool_result_policy_kinds() -> tuple[str, ...]:
    """The registered `tool_result` kinds, sorted."""
    return tuple(sorted(TOOL_RESULT_POLICY_KINDS))






def build_tool_load_policy(
    name: str, kind: str, settings: ToolLoadSettings
) -> ToolLoadPolicy:
    """One named `tool_load` policy definition."""
    return _build("tool_schema.tool_load", TOOL_LOAD_POLICY_KINDS, name, kind, settings)


def build_tool_result_policy(
    name: str, kind: str, settings: ToolResultSettings
) -> ToolResultPolicy:
    """One named `tool_result` policy definition."""
    return _build(
        "messages.tool_result", TOOL_RESULT_POLICY_KINDS, name, kind, settings
    )
