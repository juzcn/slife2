"""`context.yaml` — the development checkout's research config, and its gate.

**Read only for a home that is a checkout.**  `checkout_root(home())` is the
existing definition of the development environment (`slife2.libs.host.paths`):
a directory whose `pyproject.toml` names this project.  Production's home
(`~/.slife2`) is not one, so a `context.yaml` there is never opened even if
somebody puts one there.  The gate is on the **call's home** rather than on the
daemon's working directory on purpose: a checkout and an installation on one
machine share one set of servers, so a production call may be served by a
process that was started in the checkout.  `home()` is the caller's home for the
length of a call (`ServeTheCallersHome`), which is the same rule `slife2.yaml`
is read under.

**The file is opt-in within a checkout.**  Absent, the home runs on its
`slife2.yaml` — production behaviour with nothing traced.  Present, it is
validated strictly: an unknown key, a bad bound or an unknown policy name is
refused with the file named, never read as a silent baseline (an experiment
labelled with a config that did not load is a false result).  A reload is
per-file-stamp, so editing the file reaches the next rebuild without a restart.

**Its `context:` section replaces `slife2.yaml`'s `context:` section wholesale**
when present, and is read through the same field reader
(`slife2.libs.host.config.parse_context_settings`) so a bound is one sentence in
both files.  `context.policy` is part of that section — the same knob the
delivered `slife2.yaml` selects a policy with, so a policy chosen here is the
one a checkout runs.  Omitted, the home's own `slife2.yaml` settings stand.
There is no per-key merge: one knob, one source.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from slife2.libs.host.config import (
    ContextSettings,
    parse_context_settings,
)
from slife2.libs.host.paths import checkout_root, home
from slife2.libs.host.section import (
    Field,
    SectionError,
    parse_section,
    read_list,
    read_switch,
    read_text,
    refuse_unknown,
)
from slife2.libs.turn.policy import policy_named, policy_names

#: The research config's name, beside a checkout's `slife2.yaml`.
LAB_CONFIG_NAME = "context.yaml"

#: The one file format this build reads.
LAB_CONFIG_VERSION = 1


class LabConfigError(ValueError):
    """`context.yaml` says something this build refuses, with the file named."""


@dataclass(frozen=True)
class TraceSettings:
    """Whether and where rebuilds are traced, relative to the home."""

    #: A switch, default on: a checkout that wrote `context.yaml` wants the data.
    enabled: bool = True
    #: Directory for the per-conversation JSONL files.  Relative to the home;
    #: the default sits under `runtime/`, which a checkout's `.gitignore` keeps
    #: out of the tree.
    path: str = "runtime/context-trace"


@dataclass(frozen=True)
class EvalSettings:
    """What `slife2.lab.replay` compares by default when pointed at this home."""

    #: Policy names to replay each event through.
    policies: tuple[str, ...] = ("whole_turn",)
    #: Ceiling fractions to sweep in addition to the recorded one; empty means
    #: only the recorded settings are replayed.
    ceiling_sweep: tuple[float, ...] = ()
    #: Where the replay report is written, relative to the home.
    out: str = "runtime/eval-report.json"


@dataclass(frozen=True)
class LabConfig:
    """One checkout home's research config, as loaded and validated."""

    path: Path
    #: The effective `context:` settings for this home in lab mode, or `None`
    #: to use the home's `slife2.yaml` section.
    context: ContextSettings | None = None
    trace: TraceSettings = field(default_factory=TraceSettings)
    eval: EvalSettings = field(default_factory=EvalSettings)

    def trace_root(self, root: Path) -> Path:
        """Where this home's trace files go: `trace.path` under *root*, or itself."""
        path = Path(self.trace.path).expanduser()
        return path if path.is_absolute() else root / path

    def eval_out(self, root: Path) -> Path:
        """Where this home's replay report goes: `eval.out` under *root*, or itself."""
        path = Path(self.eval.out).expanduser()
        return path if path.is_absolute() else root / path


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
                f"{where}: {fraction} is not a window fraction (0 < c <= 1)"
            )
        fractions.append(fraction)
    return tuple(fractions)


_TRACE_FIELDS: tuple[Field, ...] = (
    Field("enabled", read_switch),
    Field("path", read_text),
)

_EVAL_FIELDS: tuple[Field, ...] = (
    Field("policies", read_list),
    Field("ceiling_sweep", _read_sweep),
    Field("out", read_text),
)


def _read_document(path: Path) -> dict[str, Any]:
    """The file's top-level mapping, or the refusal naming *path*."""
    yaml = YAML(typ="safe")
    try:
        document = yaml.load(path)
    except (YAMLError, OSError) as exc:
        raise LabConfigError(f"cannot read {path}: {exc}") from exc
    raw = {} if document is None else document
    if not isinstance(raw, dict):
        raise LabConfigError(f"{path}: expected a mapping at the top level")
    return raw


def _policy_name(name: str, where: str) -> str:
    """One policy name, checked against the registry."""
    try:
        policy_named(name)
    except ValueError as exc:
        raise SectionError(f"{where}: {exc}") from exc
    return name


def load_lab_config(path: Path) -> LabConfig:
    """Read and validate one `context.yaml`.  Raises `LabConfigError`."""
    raw = _read_document(path)
    try:
        refuse_unknown(raw, LAB_CONFIG_NAME, ("version", "context", "trace", "eval"))
        version = raw.get("version", LAB_CONFIG_VERSION)
        if isinstance(version, bool) or version != LAB_CONFIG_VERSION:
            raise SectionError(
                f"version: {version!r} is not this build's format "
                f"({LAB_CONFIG_VERSION})"
            )
        context = None
        if raw.get("context") is not None:
            context = parse_context_settings(raw["context"])
            _policy_name(context.policy, "context.policy")
        trace = parse_section(raw.get("trace"), "trace", TraceSettings(), _TRACE_FIELDS)
        settings = parse_section(raw.get("eval"), "eval", EvalSettings(), _EVAL_FIELDS)
        for name in settings.policies:
            _policy_name(name, "eval.policies")
    except SectionError as exc:
        known = ", ".join(policy_names())
        message = str(exc)
        if message.startswith(("context.policy:", "eval.policies:")):
            message += f" — known policies: {known}"
        raise LabConfigError(f"{path}: {message}") from exc
    return LabConfig(path=path, context=context, trace=trace, eval=settings)


#: What each file looked like when it was read: canonical path -> (stamp, config).
_latest: dict[Path, tuple[tuple[int, int], LabConfig]] = {}


def _stamp(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise LabConfigError(f"cannot read {path}: {exc}") from exc
    return (stat.st_mtime_ns, stat.st_size)


def lab_for_home(root: Path) -> LabConfig | None:
    """*root*'s research config if *root* is a checkout and has one, else `None`.

    **The gate is the existing development-environment detection.**  A home
    whose root is not this project's checkout — production's `~/.slife2`, a
    test's temp home — is not asked for the file at all.
    """
    if checkout_root(root) is None:
        return None
    path = root / LAB_CONFIG_NAME
    stamp = _stamp(path)
    if stamp is None:
        return None
    key = path.resolve()
    cached = _latest.get(key)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    config = load_lab_config(path)
    _latest[key] = (stamp, config)
    return config


def lab_for_call() -> LabConfig | None:
    """The research config of the home this call is for, or `None` in production."""
    return lab_for_home(home())
