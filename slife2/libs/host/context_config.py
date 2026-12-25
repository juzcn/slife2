"""`context.yaml` — a home's context-policy definitions, beside `slife2.yaml`.

**Two files, two jobs.**  `slife2.yaml` selects a policy (`context.policy:
dual_granularity`); `context.yaml` defines what the named policies are — each
one a `kind` (the implementation, `slife2.libs.turn.policy`) plus that
policy's parameters (`ceiling`, `recall_page_limit`, `min_similarity`,
`keyword_weight`, `rerank_min_score`, `compact_at`).  A policy is a
dual-granularity contract: a turn-granularity rebuild and a message-granularity
compaction, so the threshold of the compaction belongs to the same definition
as the rebuild's recall arithmetic.  No parameter is written twice: a
definition carries its own, and the selection is one name.  The same kind may
be defined more than once under different names, so `dual_granularity` and
`dual_granularity_tight` are two selectable policies the replay can compare —
an experiment is a definition and a one-line selection, not a code change.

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

from collections.abc import Mapping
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
from slife2.libs.turn.policy import (
    DUAL_GRANULARITY,
    ContextPolicy,
    PolicySettings,
    build_policy,
    policy_kinds,
)

#: The file's name, beside a home's `slife2.yaml`.
CONTEXT_CONFIG_NAME = "context.yaml"

#: The one format version this build reads.
CONTEXT_CONFIG_VERSION = 1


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

    #: Policy definition names to replay each event through.  Left out of the
    #: file, load uses `dual_granularity` when defined, otherwise every defined
    #: name; an explicit list is validated against the definitions.
    policies: tuple[str, ...] = ("dual_granularity",)
    #: Ceiling fractions to sweep in addition to the recorded one; empty means
    #: only the recorded settings are replayed.
    ceiling_sweep: tuple[float, ...] = ()
    #: Where the replay report is written, relative to the home.
    out: str = "runtime/eval-report.json"


@dataclass(frozen=True)
class ContextConfig:
    """One home's parsed `context.yaml`: definitions, trace and replay defaults."""

    #: The file it came from; `None` for the in-memory base a test injects.
    path: Path | None = None
    #: Named policy definitions, each a `kind` implementation with its settings.
    policies: Mapping[str, ContextPolicy] = field(default_factory=dict)
    trace: TraceSettings = field(default_factory=TraceSettings)
    eval: EvalSettings = field(default_factory=EvalSettings)

    def policy_names(self) -> tuple[str, ...]:
        """The defined names, sorted."""
        return tuple(sorted(self.policies))

    def policy_named(self, name: str) -> ContextPolicy:
        """The definition *name* names, or a refusal naming the defined ones."""
        found = self.policies.get(name)
        if found is None:
            known = ", ".join(self.policy_names()) or "none"
            where = self.path if self.path is not None else CONTEXT_CONFIG_NAME
            raise ContextConfigError(
                f"{where}: context.policy names {name!r}, which is not a "
                f"defined policy (defined: {known})"
            )
        return found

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


#: The parameters a policy definition may write, one tuple for validation.
_POLICY_FIELDS: tuple[Field, ...] = (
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


def _one_policy(name: str, raw: Any) -> ContextPolicy:
    """One named definition: a required `kind` and its settings."""
    where = f"policies.{name}"
    if not isinstance(raw, Mapping):
        raise SectionError(f"{where}: expected a mapping")
    spec = dict(raw)
    kind = read_text(spec.pop("kind", None), f"{where}.kind")
    if kind is None:
        known = ", ".join(policy_kinds())
        raise SectionError(f"{where}: kind is required — one of {known}")
    if kind not in policy_kinds():
        known = ", ".join(policy_kinds())
        raise SectionError(
            f"{where}.kind: unknown kind {kind!r} — known kinds: {known}"
        )
    settings = parse_section(spec, where, PolicySettings(), _POLICY_FIELDS)
    return build_policy(name, kind, settings)


def _policies(raw: Any) -> dict[str, ContextPolicy]:
    """The required `policies:` mapping, one definition per name."""
    if raw is None:
        raise SectionError(
            "policies: is required — context.yaml defines at least one policy"
        )
    entries = read_mapping(raw, "policies")
    if not entries:
        raise SectionError(
            "policies: defines no policy — at least one named definition is required"
        )
    policies: dict[str, ContextPolicy] = {}
    for name, spec in entries.items():
        if not isinstance(name, str) or not name.strip():
            raise SectionError(f"policies: {name!r} is not a policy name")
        policies[name] = _one_policy(name, spec)
    return policies


def _layout(
    raw: dict[str, Any],
) -> tuple[dict[str, ContextPolicy], TraceSettings, EvalSettings]:
    refuse_unknown(raw, CONTEXT_CONFIG_NAME, ("version", "policies", "trace", "eval"))
    version = raw.get("version", CONTEXT_CONFIG_VERSION)
    if isinstance(version, bool) or version != CONTEXT_CONFIG_VERSION:
        raise SectionError(
            f"version: {version!r} is not this build's format "
            f"({CONTEXT_CONFIG_VERSION})"
        )
    policies = _policies(raw.get("policies"))
    trace = parse_section(raw.get("trace"), "trace", TraceSettings(), _TRACE_FIELDS)
    raw_eval = raw.get("eval")
    settings = parse_section(raw_eval, "eval", EvalSettings(), _EVAL_FIELDS)
    # **An absent `eval.policies` follows the definitions when
    # `dual_granularity` is not one of them.**  The default stays
    # `dual_granularity` when the home defines it; a home that names its
    # definitions otherwise must load without writing an `eval:` section it
    # never asked for.
    if not (isinstance(raw_eval, dict) and "policies" in raw_eval):
        if DUAL_GRANULARITY.name in policies:
            settings = replace(settings, policies=(DUAL_GRANULARITY.name,))
        else:
            settings = replace(settings, policies=tuple(sorted(policies)))
    defined = ", ".join(sorted(policies))
    for name in settings.policies:
        if name not in policies:
            raise SectionError(
                f"eval.policies: {name!r} is not a defined policy (defined: {defined})"
            )
    return policies, trace, settings


def load_context_config(path: Path) -> ContextConfig:
    """Read and validate one `context.yaml`.  Raises `ContextConfigError`."""
    if not path.is_file():
        raise ContextConfigError(
            f"no {CONTEXT_CONFIG_NAME} at {path}: a home defines its context "
            f"policies there, and slife2 has no built-in definition to stand in "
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
        policies, trace, settings = _layout(raw)
    except SectionError as exc:
        raise ContextConfigError(f"{path}: {exc}") from exc
    return ContextConfig(path=path, policies=policies, trace=trace, eval=settings)


def builtin_context_config() -> ContextConfig:
    """The in-memory base for a config that names no file.

    `default_config()` carries this so a test that injects a `Config` has a
    working `dual_granularity` without writing a home.  A home file is always
    loaded from disk; no real home falls back to this.
    """
    return ContextConfig(
        path=None,
        policies={DUAL_GRANULARITY.name: DUAL_GRANULARITY},
        trace=TraceSettings(enabled=False),
        eval=EvalSettings(),
    )
