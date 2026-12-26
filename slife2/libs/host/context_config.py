"""`context.yaml` — a home's context surfaces and their policies, beside `slife2.yaml`.

**No global context policy: context engineering is a tree of surfaces.**  Each
surface — and, in time, each sub-surface — owns its own named policies and its
own selection; `slife2.yaml` carries no context section.  Today the tree has
two top-level surfaces, each a container of two leaf sub-surfaces:

* `tool_schema` holds `tool_load` (autoload + unload/threshold, kind
  `autoload_unload`), the tool definitions the model holds.
* `messages` holds `tool_result` (an oversized result's fitted window + its
  dump file: `keep_head_dump` keeps the head, `keep_head_tail_dump` keeps the
  head and the tail and omits the middle) and `live_context` (each definition
  is a `kind` plus its parameters — `ceiling`, `recall_page_limit`,
  `min_similarity`, `keyword_weight`, `rerank_min_score`, `compact_at` — a
  dual-granularity contract of a turn-granularity rebuild and a
  message-granularity compaction).

Every leaf surface node has `policy:` (the selected definition name) and
`policies:` (named definitions, each a `kind` and that surface's parameters);
other mapping keys are sub-surfaces.  The same kind may be defined more than
once under different names, so `dual_granularity` and `dual_granularity_tight`
are two selectable policies the replay can compare — an experiment is a
definition and a one-line selection, not a code change.

**Delivered like `slife2.yaml`.**  The installer seeds it into every home (the
shipped copy follows the release; the replaced one is kept as
`context-deprecated.yaml`), the sdist ships it, and a checkout's copy is the
live one.  There is no separate research mode: production and a development
checkout read the same file through the same loader.  A missing or invalid file
is refused at config load, naming the file — a definition that did not load is
not a silent return to a built-in policy.  `config.load_cached` stamps this
file too, so editing a definition or its selection reaches the next call.

Two optional sections exist for research and are inert unless written:
`trace:` (one JSONL event per rebuild, `trace.enabled: false` in the shipped
copy) and `eval:` (defaults for `python -m slife2.lab.replay`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from slife2.libs.host.section import (
    Field,
    SectionError,
    bound,
    parse_section,
    read_int,
    read_list,
    read_mapping,
    read_number,
    read_switch,
    read_text,
    refuse_unknown,
)
from slife2.libs.live_context import (
    MessagesPolicy,
    MessagesSettings,
    build_messages_policy,
    messages_policy_kinds,
    shipped_messages_policy,
)
from slife2.libs.turn.policy import (
    AUTOLOAD_UNLOAD,
    DEFAULT_TOOL_RESULT_BYTES,
    KEEP_HEAD_DUMP,
    KEEP_HEAD_TAIL_DUMP,
    MIN_TOOL_RESULT_BYTES,
    ToolLoadPolicy,
    ToolLoadSettings,
    ToolResultPolicy,
    ToolResultSettings,
    build_tool_load_policy,
    build_tool_result_policy,
    required_autoload,
    tool_load_policy_kinds,
    tool_result_policy_kinds,
)

#: The file's name, beside a home's `slife2.yaml`.
CONTEXT_CONFIG_NAME = "context.yaml"

#: The one format version this build reads.
CONTEXT_CONFIG_VERSION = 2


class ContextConfigError(ValueError):
    """`context.yaml` is missing, unreadable, or says something refused."""


@dataclass(frozen=True)
class TraceSettings:
    """Whether and where rebuilds are traced, relative to the home or its file.

    **Off unless written**: the shipped `context.yaml` sets `enabled: false`
    so an installed home does not write research data; a researcher flips the
    switch in the home's file.
    """

    enabled: bool = False
    #: Directory for the per-conversation JSONL files.  Relative to
    #: `context.yaml`'s home; the default sits under `runtime/`, which a
    #: checkout's `.gitignore` keeps out of the tree.
    path: str = "runtime/context-trace"


@dataclass(frozen=True)
class EvalSettings:
    """What `python -m slife2.lab.replay` compares by default for this home."""

    #: `messages.live_context` policy names to replay each event through.  Left out
    #: of the file, load uses `dual_granularity` when defined, otherwise every
    #: defined name; an explicit list is validated against the definitions.
    policies: tuple[str, ...] = ("dual_granularity",)
    #: Ceiling fractions to sweep in addition to the recorded one; empty means
    #: only the recorded settings are replayed.
    ceiling_sweep: tuple[float, ...] = ()
    #: Where the replay report is written, relative to the home.
    out: str = "runtime/eval-report.json"


@dataclass(frozen=True)
class Surface:
    """One leaf surface of `context.yaml`: its selection and named policies."""

    #: The surface's dotted path, e.g. `tool_schema.tool_load` or `messages`.
    path: str
    #: The name of the definition this surface runs.
    selected: str
    #: The named definitions, each a policy of that surface's kind.
    policies: Mapping[str, Any]

    def policy(self) -> Any:
        """The definition `policy:` selects."""
        found = self.policies.get(self.selected)
        if found is None:
            known = ", ".join(sorted(self.policies)) or "none"
            raise ContextConfigError(
                f"{self.path}.policy names {self.selected!r}, which is not a "
                f"defined policy (defined: {known})"
            )
        return found


@dataclass(frozen=True)
class ContextConfig:
    """One home's parsed `context.yaml`: surface policies, trace and replay defaults."""

    #: The file it came from; `None` for the in-memory base a test injects.
    path: Path | None = None
    #: Leaf surface path -> its selection and named definitions.
    surfaces: Mapping[str, Surface] = field(default_factory=dict)
    trace: TraceSettings = field(default_factory=TraceSettings)
    eval: EvalSettings = field(default_factory=EvalSettings)

    def named(self, path: str, name: str) -> Any:
        """The definition *name* on surface *path*, or a refusal naming the defined ones."""
        surface = self.surfaces.get(path)
        where = self.path if self.path is not None else CONTEXT_CONFIG_NAME
        if surface is None:
            raise ContextConfigError(f"{where}: surface {path!r} is not defined")
        found = surface.policies.get(name)
        if found is None:
            known = ", ".join(sorted(surface.policies)) or "none"
            raise ContextConfigError(
                f"{where}: {path}.policy names {name!r}, which is not a "
                f"defined policy (defined: {known})"
            )
        return found

    def selected(self, path: str) -> Any:
        """The policy surface *path* selects."""
        surface = self.surfaces.get(path)
        where = self.path if self.path is not None else CONTEXT_CONFIG_NAME
        if surface is None:
            raise ContextConfigError(f"{where}: surface {path!r} is not defined")
        return surface.policy()

    def tool_load_policy(self) -> ToolLoadPolicy:
        """The selected `tool_schema.tool_load` policy."""
        return self.selected("tool_schema.tool_load")

    def tool_result_policy(self) -> ToolResultPolicy:
        """The selected `messages.tool_result` policy."""
        return self.selected("messages.tool_result")

    def messages_policy(self) -> MessagesPolicy:
        """The selected `messages.live_context` policy."""
        return self.selected("messages.live_context")

    def messages_names(self) -> tuple[str, ...]:
        """The defined `messages.live_context` policy names, sorted."""
        return tuple(sorted(self.surfaces["messages.live_context"].policies))

    def messages_named(self, name: str) -> MessagesPolicy:
        """The `messages.live_context` definition *name* names, or a refusal."""
        return self.named("messages.live_context", name)

    def selected_policies(self) -> dict[str, Any]:
        """The selected policy of every surface, keyed by its dotted path."""
        return {
            path: surface.policy() for path, surface in sorted(self.surfaces.items())
        }

    def selecting(self, path: str, name: str) -> ContextConfig:
        """A copy with surface *path* selecting definition *name*."""
        self.named(path, name)
        surface = self.surfaces[path]
        return replace(
            self, surfaces={**self.surfaces, path: replace(surface, selected=name)}
        )

    def _home(self, fallback: Path) -> Path:
        return self.path.parent if self.path is not None else fallback

    def trace_root(self, home: Path) -> Path:
        """Where this home's trace files go: `trace.path` under the home, or itself."""
        path = Path(self.trace.path).expanduser()
        return path if path.is_absolute() else self._home(home) / path

    def eval_out(self, home: Path) -> Path:
        """Where this home's replay report goes: `eval.out` under the home, or itself."""
        path = Path(self.eval.out).expanduser()
        return path if path.is_absolute() else self._home(home) / path


#: The parameters a `messages.live_context` policy definition may write.
_MESSAGES_FIELDS: tuple[Field, ...] = (
    Field(
        "ceiling",
        read_number,
        check=bound(
            lambda fraction: 0 < fraction <= 1,
            "{value} is not a window fraction (0 < ceiling <= 1)",
        ),
    ),
    Field(
        "recall_page_limit",
        read_int,
        check=bound(lambda page: page >= 1, "{value} recalls nothing"),
    ),
    # **A cosine is a similarity in [0, 1]**, so `min_similarity: 2` is a gate
    # nothing can pass — and it would recall nothing from the meaning leg
    # *silently*, since a keyword hit is exempt and the turn would simply run
    # on less context than the operator asked for.
    Field(
        "min_similarity",
        read_number,
        check=bound(
            lambda score: 0 <= score <= 1,
            "{value} is not a similarity (0-1)",
        ),
    ),
    Field(
        "keyword_weight",
        read_number,
        check=bound(lambda weight: weight >= 0, "{value} is negative"),
    ),
    Field(
        "rerank_min_score",
        read_number,
        check=bound(
            lambda score: 0 <= score <= 1,
            "{value} is not a score (0-1)",
        ),
    ),
    Field(
        "compact_at",
        read_number,
        check=bound(
            lambda fraction: 0 <= fraction <= 1,
            "{value} is not a window fraction (0 <= compact_at <= 1)",
        ),
    ),
)

_TRACE_FIELDS: tuple[Field, ...] = (
    Field("enabled", read_switch),
    Field("path", read_text),
)


def _read_sweep(value: Any, where: str) -> tuple[float, ...] | None:
    """A list of ceiling fractions, each in (0, 1]."""
    if value is None:
        return None
    if not isinstance(value, list):
        raise SectionError(f"{where}: expected a list of ceiling fractions")
    fractions: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise SectionError(f"{where}: expected ceiling fractions, got {item!r}")
        fraction = float(item)
        if not 0 < fraction <= 1:
            raise SectionError(
                f"{where}: {fraction} is not a window fraction (0 < ceiling <= 1)"
            )
        fractions.append(fraction)
    return tuple(fractions)


_EVAL_FIELDS: tuple[Field, ...] = (
    Field("policies", read_list),
    Field("ceiling_sweep", _read_sweep),
    Field("out", read_text),
)


def _autoload_names_are_entered(names: tuple[str, ...], where: str) -> None:
    """A tool name in the autoload list cannot be blank."""
    if any(not name.strip() for name in names):
        raise SectionError(f"{where}: a tool name cannot be blank")


def _autoload_keeps_the_required_set(
    names: tuple[str, ...], where: str, required: tuple[str, ...]
) -> None:
    """**The autoload list has to keep the names the system works by.**

    *required* is `required_autoload(policy)`: the base `REQUIRED_AUTOLOAD` —
    the set a request cannot run without — plus the selected
    `messages.live_context` policy's own tools.  A harness pair naming a tool
    the request does not declare is a 400 the model could not avoid, so a
    config that drops one of them is refused here rather than at that turn.
    Writing the policy without `autoload` keeps the default set (the required
    ones); writing it adds to the required set only by being a superset, never
    by replacing it.
    """
    missing = [name for name in required if name not in names]
    if missing:
        raise SectionError(
            f"{where}: missing {', '.join(missing)} — the system works by "
            f"these, so they must stay in the list"
        )


_TOOL_LOAD_FIELDS: tuple[Field, ...] = (
    Field(
        "threshold",
        read_int,
        # A threshold of zero is a tool list that is always empty, which is not
        # a configuration to accept quietly: the model would have `tool_search`
        # and no way to keep what it found.
        check=bound(
            lambda count: count >= 1,
            "{value} would evict every tool the model loads, leaving it a "
            "search it cannot keep",
        ),
    ),
    Field("autoload", read_list, check=_autoload_names_are_entered),
)


def _migrated_to_bytes(value: Any, where: str) -> Any:
    """`tokens:` — the key's old name, with the sentence that says so."""
    raise SectionError(
        f"{where} is now `bytes` — the bound is a size, not a token budget; "
        f"32 KiB is 32768, or leave the key out"
    )


_TOOL_RESULT_FIELDS: tuple[Field, ...] = (
    # `tokens` first, so a definition that still says it gets the migration
    # sentence rather than a bound about `bytes`.
    Field("tokens", _migrated_to_bytes),
    Field(
        "bytes",
        read_int,
        # A budget below the window's own address is a reader that can return no
        # line at all and a truncation that can keep no head.
        check=bound(
            lambda size: size >= MIN_TOOL_RESULT_BYTES,
            "{value} is smaller than the window's own address — set at least "
            f"{MIN_TOOL_RESULT_BYTES} (the default is "
            f"{DEFAULT_TOOL_RESULT_BYTES}), or leave the key out",
        ),
    ),
)


#: The sub-surfaces each container surface accepts.
_SURFACE_CHILDREN: dict[str, tuple[str, ...]] = {
    "tool_schema": ("tool_load",),
    "messages": ("tool_result", "live_context"),
    "tool_schema.tool_load": (),
    "messages.tool_result": (),
    "messages.live_context": (),
}

#: Each leaf surface's settings type, field tuple, kind list and builder.
_LEAF_SURFACES: dict[
    str,
    tuple[
        Any,
        tuple[Field, ...],
        Callable[[], tuple[str, ...]],
        Callable[[str, str, Any], Any],
    ],
] = {
    "tool_schema.tool_load": (
        ToolLoadSettings(),
        _TOOL_LOAD_FIELDS,
        tool_load_policy_kinds,
        build_tool_load_policy,
    ),
    "messages.tool_result": (
        ToolResultSettings(),
        _TOOL_RESULT_FIELDS,
        tool_result_policy_kinds,
        build_tool_result_policy,
    ),
    "messages.live_context": (
        MessagesSettings(),
        _MESSAGES_FIELDS,
        messages_policy_kinds,
        build_messages_policy,
    ),
}


def _one_policy(
    path: str, name: str, raw: Any, required: tuple[str, ...] = ()
) -> Any:
    """One named definition on leaf surface *path*: `kind` plus its settings.

    *required* is the full required autoload set for the selected
    `messages.live_context` policy, handed in for `tool_schema.tool_load`
    only: an omitted `autoload` defaults to it, and a written one must hold it.
    """
    where = f"{path}.policies.{name}"
    if not isinstance(raw, Mapping):
        raise SectionError(f"{where}: expected a mapping")
    base, fields, kinds, build = _LEAF_SURFACES[path]
    spec = dict(raw)
    kind = read_text(spec.pop("kind", None), f"{where}.kind")
    if kind is None:
        known = ", ".join(kinds())
        raise SectionError(f"{where}: kind is required — one of {known}")
    if kind not in kinds():
        known = ", ".join(kinds())
        raise SectionError(
            f"{where}.kind: unknown kind {kind!r} — known kinds: {known}"
        )
    if path == "tool_schema.tool_load" and required:
        base = replace(base, autoload=required)
    settings = parse_section(spec, where, base, fields)
    if path == "tool_schema.tool_load" and required:
        _autoload_keeps_the_required_set(settings.autoload, where, required)
    return build(name, kind, settings)


def _parse_surface(
    path: str,
    raw: Any,
    out: dict[str, Surface],
    *,
    required: tuple[str, ...] = (),
) -> None:
    """Read one surface node: a container of sub-surfaces or a leaf with policies."""
    children = _SURFACE_CHILDREN[path]
    if children:
        if raw is None:
            raise SectionError(
                f"{path}: is required — it holds the sub-surfaces {', '.join(children)}"
            )
        if not isinstance(raw, Mapping):
            raise SectionError(f"{path}: expected a mapping of sub-surfaces")
        refuse_unknown(raw, path, children)
        for child in children:
            child_path = f"{path}.{child}"
            if child not in raw:
                raise SectionError(f"{child_path}: is required")
            _parse_surface(child_path, raw[child], out, required=required)
        return

    if raw is None:
        raise SectionError(
            f"{path}: is required — a surface defines at least one policy and selects one"
        )
    if not isinstance(raw, Mapping):
        raise SectionError(f"{path}: expected a mapping")
    refuse_unknown(raw, path, ("policy", "policies"))
    spec = dict(raw)
    entries = read_mapping(spec.get("policies"), f"{path}.policies")
    if not entries:
        raise SectionError(
            f"{path}.policies: defines no policy — at least one named definition is required"
        )
    policies: dict[str, Any] = {}
    for name, one in entries.items():
        if not isinstance(name, str) or not name.strip():
            raise SectionError(f"{path}.policies: {name!r} is not a policy name")
        policies[name] = _one_policy(path, name, one, required)
    selected = read_text(spec.get("policy"), f"{path}.policy")
    if selected is None:
        known = ", ".join(sorted(policies))
        raise SectionError(
            f"{path}.policy: names one of the defined policies ({known})"
        )
    if selected not in policies:
        known = ", ".join(sorted(policies))
        raise SectionError(
            f"{path}.policy: {selected!r} is not a defined policy (defined: {known})"
        )
    out[path] = Surface(path=path, selected=selected, policies=policies)


_TOP_SURFACES = ("tool_schema", "messages")


def _layout(
    raw: dict[str, Any],
) -> tuple[dict[str, Surface], TraceSettings, EvalSettings]:
    refuse_unknown(
        raw,
        CONTEXT_CONFIG_NAME,
        ("version", "tool_schema", "messages", "trace", "eval"),
    )
    version = raw.get("version", CONTEXT_CONFIG_VERSION)
    if isinstance(version, bool) or version != CONTEXT_CONFIG_VERSION:
        raise SectionError(
            f"version: {version!r} is not this build's format "
            f"({CONTEXT_CONFIG_VERSION})"
        )
    surfaces: dict[str, Surface] = {}
    for name in _TOP_SURFACES:
        if name not in raw:
            raise SectionError(f"{name}: is required — context.yaml defines it")
    # `messages` is read before `tool_schema` so the selected live_context
    # policy's required tool names are known when `autoload` is read: an
    # omitted list defaults to them, and a written one must hold them.
    _parse_surface("messages", raw.get("messages"), surfaces)
    live = surfaces["messages.live_context"].policy()
    _parse_surface(
        "tool_schema",
        raw.get("tool_schema"),
        surfaces,
        required=required_autoload(live),
    )
    trace = parse_section(raw.get("trace"), "trace", TraceSettings(), _TRACE_FIELDS)
    raw_eval = raw.get("eval")
    settings = parse_section(raw_eval, "eval", EvalSettings(), _EVAL_FIELDS)
    messages = surfaces["messages.live_context"].policies
    shipped = shipped_messages_policy()
    # **An absent `eval.policies` follows the definitions when
    # `dual_granularity` is not one of them.**  The default stays
    # `dual_granularity` when the home defines it; a home that names its
    # definitions otherwise must load without writing an `eval:` section it
    # never asked for.
    if not (isinstance(raw_eval, dict) and "policies" in raw_eval):
        if shipped.name in messages:
            settings = replace(settings, policies=(shipped.name,))
        else:
            settings = replace(settings, policies=tuple(sorted(messages)))
    defined = ", ".join(sorted(messages))
    for name in settings.policies:
        if name not in messages:
            raise SectionError(
                f"eval.policies: {name!r} is not a defined live_context policy "
                f"(defined: {defined})"
            )
    return surfaces, trace, settings


def load_context_config(path: Path) -> ContextConfig:
    """Read and validate one `context.yaml`.  Raises `ContextConfigError`."""
    if not path.is_file():
        raise ContextConfigError(
            f"no {CONTEXT_CONFIG_NAME} at {path}: a home defines its context "
            f"surfaces there, and slife2 has no built-in definition to stand in "
            f"for it. The installer seeds it beside slife2.yaml."
        )
    yaml = YAML(typ="safe")
    try:
        document = yaml.load(path)
    except (YAMLError, OSError) as exc:
        raise ContextConfigError(f"cannot read {path}: {exc}") from exc
    raw = {} if document is None else document
    if not isinstance(raw, dict):
        raise ContextConfigError(f"{path}: expected a mapping at the top level")
    try:
        surfaces, trace, settings = _layout(raw)
    except SectionError as exc:
        raise ContextConfigError(f"{path}: {exc}") from exc
    return ContextConfig(path=path, surfaces=surfaces, trace=trace, eval=settings)


def builtin_context_config() -> ContextConfig:
    """The in-memory base for a config that names no file.

    `default_config()` carries this so a test that injects a `Config` has a
    working surface selection without writing a home.  A home file is always
    loaded from disk; no real home falls back to this.
    """
    shipped = shipped_messages_policy()
    load = replace(
        AUTOLOAD_UNLOAD,
        settings=replace(
            AUTOLOAD_UNLOAD.settings, autoload=required_autoload(shipped)
        ),
    )
    return ContextConfig(
        path=None,
        surfaces={
            "tool_schema.tool_load": Surface(
                path="tool_schema.tool_load",
                selected=load.name,
                policies={load.name: load},
            ),
            "messages.tool_result": Surface(
                path="messages.tool_result",
                selected=KEEP_HEAD_TAIL_DUMP.name,
                policies={
                    KEEP_HEAD_DUMP.name: KEEP_HEAD_DUMP,
                    KEEP_HEAD_TAIL_DUMP.name: KEEP_HEAD_TAIL_DUMP,
                },
            ),
            "messages.live_context": Surface(
                path="messages.live_context",
                selected=shipped.name,
                policies={shipped.name: shipped},
            ),
        },
        trace=TraceSettings(enabled=False),
        eval=EvalSettings(),
    )
