"""Where slife2 keeps things.

**Two roots, because there are two kinds of fact.**  A *home* is a data
directory: one config, one set of playbooks, and the agents whose data lives in
it.  **A directory may hold several agents**, and then they share its config and
its catalogue, which is the whole of what "the same `--data-dir` shares
`tools.db`" means.  What a name is *not* is a property of one: it is an identity
claimed once on the machine (`slife2.libs.host.runtime.agent_claim_path`), so
`--agent jack --data-dir D` names the agent and says where its files go, and the
directory a name used before is not remembered.  The *daemons* are one set per machine —
`slife2.libs.host.launcher` shares them by endpoint, whatever started them — so
everything describing a running server is a fact about the machine, and it gets a
root of its own rather than a copy per home.

    <data>/                     one home
      slife2.yaml   the config; a home requires it
      AGENTS.md     the model's guide to its tools, included in every system
                    prompt; a home requires it, as it requires the config
      skills/       <name>/SKILL.md — the playbooks the model may read
      agents/       everything that belongs to one agent, one directory each
        tools.db      the tool catalogue — one file for the home, and the
                      only thing here that is not an agent's own
        <agent>/      turns.db    the conversation, and what it runs on
                      schedule.db what this agent has scheduled, and every
                                  fire of it — the ledger `slife2-schedule`
                                  keeps, and the file it finds agents by
                      cabinet/    notes, diary, saved files, reports, dumps
                                  and images — as markdown and bytes a person
                                  can open, with the index over them
                                  (`.index.db`) inside
                      a2a-files/  files the peer and subagent networks
                                  delivered, one directory per message batch
                      media/      what this agent generated
                      wechat.yaml this agent's WeChat login
                      subagents/  what this agent made, one directory each —
                                  everything below is the same shape again for a
                                  subagent: its conversation, its cabinet, its
                                  ledgers, its work
                        <subagent>/  and it belongs to its parent by being
                                  underneath it, so removing the directory is
                                  removing the subagent

    <runtime>/                  the machine's daemons
      servers/      a record per running server: its pid, its url, its config
      logs/         what each server printed — see `tail_log`
      locks/        the per-endpoint start lock two launchers race on
      agents/       the claims: which process is running under an agent name
      clients/      who is using the shared servers, so the last one out can
                    take them down — with the pid, agent and start token that
                    say whether it still is
      homes/       every data directory this machine has run an agent in

**Which root a path comes from is the whole of the design.**  `runtime/` holds
what a *machine* has: one set of servers, so one record of them, one lock
namespace, one log each, and one claim per agent name — and a second copy of any
of those disagreeing with the first is a bug rather than redundancy.  It is also
*reconstructible*: delete it and the next start rebuilds what it needs.

`agents/` and `skills/` are a *home's*, and they are not reconstructible.
Anything that would be a disaster to lose lives there.

**And a home is what a call belongs to.**  The servers are shared, so the
process that writes an agent's turn file is not the process that was started
with `--data-dir`: it is whichever one is already up, and it resolves
`agents/<agent>/…` in *the caller's* home rather than its own — see `home`,
which is where a call's home is read, and `in_home`, which is how a server
puts one around the work it does for a call.  The daemon's own config and its
own bookkeeping stay in `data_dir()`: `slife2.yaml` is read from the home the
process was started in, and a record is written where the machine keeps them.

**Where the home is depends on what you are running.**  The working directory
that is this checkout is the development environment and keeps its data beside
itself, so the checked-in `slife2.yaml` is the one in use and the databases are
directories you can open; every other working directory is production and keeps
its home at `~/.slife2`, per-user and independent of wherever it was started
from.  See `data_dir`.  The machine config follows the same rule
(`machine_config_path`), so a checkout never loads an older installation's copy.
The machine's runtime is `~/.slife2/runtime` either way, and a checkout and an
installation on one machine share one set of daemons while their endpoint tables
agree.

**The homes are listed, and that list is how a shared daemon finds them.**  No
server holds a registry of agents: the schedule plugin finds a home's ledgers by
walking its `agents/`, the WeChat plugin its logins — and each of those walks is
per home, so a daemon serving two homes has to be able to name them.  `register_home` is a client saying which home it
is in, `known_homes` is a daemon reading the list, and a home a process was
itself started in counts whether or not anybody registered it.

**`agents/` is one directory per agent, and the whole of one agent.**  A
conversation, a cabinet, a login and whatever it generated live under the name
they belong to, so backing one up, copying one to another machine or deleting
one is one operation — the property a cabinet already claimed for itself, one
level up.  **Nothing inside is named after the agent**: the directory says whose
it is, and a file repeating it would be a name to keep in step with a rename.

The catalogue is the exception, and it is why it sits beside the agent
directories rather than in one: `tools.db` describes the tool *set*, which is
everybody's and therefore nobody's.

`skills/` is the third kind of thing, and it is beside the config rather than
under `runtime/` for the reason the config is: it is **written by a person**,
not generated by a run.  In a checkout that means it is checked in and the
skills in front of you are the ones in use, exactly as `slife2.yaml` is.
`AGENTS.md` shares the placement and not the ownership: it is the system's
delivered guide to the model's tools, checked in with the project rather than
generated by a run, and a reinstall replaces it.  It is required, as the config
is.

**The cabinet is the fourth, and it is one directory per agent** rather than a
file: its markdown and a saved file's bytes are what a person opens, and its
index (`.index.db`, hidden) sits inside the directory it indexes so that a
cabinet can be copied, backed up or deleted as one thing.  That is why its path
is not derivable from the data directory alone — `slife2.plugins.cabinet.store`
owns those two names, and the layout is stable, so existing documents are
adopted by copying the directory in.

`SLIFE2_DATA_DIR` overrides where the home is, and is what `--data-dir` sets;
`SLIFE2_RUNTIME_DIR` overrides where the machine's runtime is.  Both exist for
the same reason — a test that wrote into a developer's real state would be a test
that passes on a clean machine and fails on a busy one — and neither is a knob an
operator is expected to turn.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import tempfile
import time
from collections.abc import Generator
from contextvars import ContextVar
from pathlib import Path
from typing import NamedTuple

import slife2.helpers.timeouts as _T

#: The environment variable naming the data directory.
DATA_ENV_VAR = "SLIFE2_DATA_DIR"

#: The environment variable naming the machine's runtime directory.  Set by
#: nothing a person runs — `--data-dir` has no counterpart flag, because the
#: runtime is not a choice an operator makes but a fact about the machine — and
#: set by the test suite, which may not write into the machine it runs on.
RUNTIME_ENV_VAR = "SLIFE2_RUNTIME_DIR"


def add_data_dir_argument(parser: argparse.ArgumentParser) -> None:
    """Add `--data-dir`, the one flag every entry point accepts.

    Here rather than written into each parser because there are two of them —
    the CLI's and the servers' — and a flag whose help text and meaning are
    copied into both is a flag that drifts.  It decides which home everything
    reads — its `slife2.yaml`, agents, skills, jobs and databases.  The
    machine-wide runtime directory is *not* under it (`runtime_dir`): records,
    locks and logs belong to the machine, not to a home.
    """
    parser.add_argument(
        "--data-dir",
        default=None,
        help=(
            "where this home lives: slife2.yaml, skills, jobs, agents and the "
            "databases they write (the runtime records are machine-wide)"
        ),
    )


def apply_data_dir(args: argparse.Namespace) -> None:
    """Honour `--data-dir` by putting it in the environment.

    Set in the environment rather than passed down: the servers a process starts
    must look in the same folder, and an inherited variable is harder to forget
    than an argument.  Both entry points therefore call this immediately after
    parsing, before anything reaches :func:`data_dir`.
    """
    if args.data_dir:
        os.environ[DATA_ENV_VAR] = args.data_dir


#: What a checkout of this project has at its root.  Its presence, naming this
#: project, is what "a development environment" means here.
_CHECKOUT_MARKER = "pyproject.toml"
_PROJECT_NAME = 'name = "slife2"'


def checkout_root(directory: Path | None = None) -> Path | None:
    """The *directory* itself when it is this checkout, else `None`.

    **The working directory decides.**  It is the development environment when
    its `pyproject.toml` names this project; every other directory is
    production, a subdirectory of a checkout included.  A person runs what they
    pointed at, and a parent's marker is not a fact about the directory they
    chose.

    Deliberately a *specific* signal — a `pyproject.toml` that names this
    project — rather than "there is a `.git` here" or "there is a `slife2.yaml`
    here".  Both of those are true of other projects' directories and of a
    production folder somebody happened to put a config in, and being wrong
    about this decides where a database is written.

    **A marker that cannot be read is not a marker that is not there.**  Only
    "no such file" answers `None`; a permissions error, or a directory sitting
    where the marker should be, raises, because reading either as "not a
    checkout" would send a development run's whole data directory to `~/.slife2`
    with nothing said.
    """
    start = (directory or Path.cwd()).resolve()
    marker = start / _CHECKOUT_MARKER
    try:
        text = marker.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None
    return start if _PROJECT_NAME in text else None


def data_dir() -> Path:
    """The one directory slife2 keeps its files in.

    **The working directory decides what you are running.**  It is the
    development environment when its `pyproject.toml` names this project, and
    then everything lives at its root — the checked-in `slife2.yaml` is the one
    read, `agents/` is a directory you can open, and deleting the checkout
    deletes the lot.  Every other working directory is production and keeps its
    home at `~/.slife2`, per-user and independent of wherever it was started
    from.  That is the design rather than a fallback: a subdirectory of a
    checkout is a production directory, and a marker that cannot be read raises
    rather than being read as one.

    `SLIFE2_DATA_DIR` overrides both, and `--data-dir` sets that.
    """
    override = os.environ.get(DATA_ENV_VAR)
    path = (
        Path(override)
        if override
        # The working directory is not asked about when an override names the
        # home, and a marker that cannot be read does not refuse a home the
        # caller named.
        else (checkout_root() or Path.home() / ".slife2")
    )
    return _made(path, "the data directory", DATA_ENV_VAR, flag="`--data-dir`")


def _made(path: Path, what: str, variable: str, *, flag: str = "") -> Path:
    """*path* as a directory, or the one-line configuration refusal.

    **A path that exists and is not a directory is a configuration mistake, not
    a crash.**  `mkdir` answers it with a bare `FileExistsError`, which reached
    the CLI before any `ConfigError` handler and printed a traceback — for the
    one mistake whose fix ("point it at a directory") is already known here.
    The import is at the call because `config.py` imports this module at load;
    by the time a directory is resolved, the config module is complete.
    """
    from slife2.libs.host.config import ConfigError

    if path.exists() and not path.is_dir():
        named = f"{flag} or {variable}" if flag else variable
        raise ConfigError(
            f"{what} {path} exists and is not a directory — "
            f"point {named} at a directory"
        )
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ConfigError(f"{what} {path} could not be created: {exc}") from exc
    return path


def runtime_dir() -> Path:
    """Where this machine's daemons record that they are running.  Safe to delete.

    **Not under the data directory, and that is the point.**  The servers are one
    set per machine (`slife2.libs.host.launcher._reuse` shares them by endpoint), so a
    record naming a pid, the lock two launchers race on, the log a failed start
    is read from and the claim holding an agent name are all facts about *the
    machine* — and a copy of each per home is a copy that can disagree with the
    others.

    `~/.slife2/runtime` rather than a per-OS state directory, because
    `~/.slife2` is already this project's home-directory root (`data_dir`) — and
    for an installation the two coincide, so nothing moves.  A checkout moves it
    out of the working tree, which is the correction: a daemon's bookkeeping is
    not a checkout's file to commit, delete, or carry to another machine.
    """
    override = os.environ.get(RUNTIME_ENV_VAR)
    path = Path(override) if override else Path.home() / ".slife2" / "runtime"
    return _made(path, "the runtime directory", RUNTIME_ENV_VAR)


#: The environment variable naming the machine-level config file.  The suite
#: sets it so a test never reads the developer's machine; an operator sets it
#: only to move the file.
MACHINE_ENV_VAR = "SLIFE2_MACHINE_CONFIG"

#: The file's name: the shipped template, the seeded machine file, and the
#: checkout's own in the development environment.
MACHINE_CONFIG_NAME = "machine.yaml"


def machine_config_path() -> Path:
    """The machine config: one file for the plugin endpoints and the one tunnel.

    **Not under a home**, because the plugins are one set per machine
    (`slife2.libs.host.launcher._reuse` shares them by endpoint): `servers:`,
    `file-tunnel:` and `wsl_port_offset` are facts about the machine, and a copy
    per home is the disagreement the split exists to prevent.

    **In the development environment it is the checkout's own `machine.yaml`**,
    by the same working-directory rule as `data_dir`: the file checked in beside
    `slife2.yaml` moves with the code that reads it.  Pointed at
    `~/.slife2/machine.yaml` instead, a checkout that renamed or dropped a
    machine key loaded the copy an older installation had seeded and was refused
    at startup — the two versions are not independent when only one of them is
    the checkout's.  Every other working directory is production and reads the
    machine's file; a subdirectory of a checkout is production too.

    `SLIFE2_MACHINE_CONFIG` overrides both.  The launcher pins the resolved
    path into every server it spawns (`slife2.libs.host.runtime.spawn`),
    because a daemon's working directory is the runtime directory rather than
    the checkout and it would otherwise resolve the production file.

    A missing file is the built-in defaults; this never creates it.
    """
    override = os.environ.get(MACHINE_ENV_VAR)
    if override:
        return Path(override)
    if checkout := checkout_root():
        return checkout / MACHINE_CONFIG_NAME
    return Path.home() / ".slife2" / MACHINE_CONFIG_NAME


#: The data directory the files being resolved belong to, when a call named one.
#:
#: A context variable rather than an argument, because it has to reach code that
#: has no idea a call is in progress — every `agent_dir(agent)` in every plugin —
#: and because a *server* is the one place it is ever set.  `None` means "this
#: process's own", which is what a client, a launcher and a test all are.
_HOME: ContextVar[Path | None] = ContextVar("slife2_home", default=None)


@contextlib.contextmanager
def in_home(root: str | Path | None) -> Generator[None]:
    """Resolve this home's files as `root`'s for the length of the block.

    The one way the ambient home is ever set, and it is set **around a whole
    call** rather than consulted at each path: a server is shared, so the home
    is a property of the request in front of it, and everything that request
    reaches — the turn file it opens, the cabinet it writes to, the catalogue it
    reads — belongs to the caller rather than to the process.

    `None` and `""` mean "no home was named", which is not an error: it is the
    daemon's own home.
    """
    token = _HOME.set(Path(root) if root else None)
    try:
        yield
    finally:
        _HOME.reset(token)


def home() -> Path:
    """The data directory to resolve a *home's* files in.

    **The caller's if a call named one, this process's otherwise.**  Everything
    below that resolves `slife2.yaml`, `agents/`, `skills/` or the catalogue goes
    through here; everything that resolves a record, a lock, a log or a claim
    does not, because that is the machine's (`runtime_dir`).

    This process's own is the fallback rather than an error, and it is the
    common case in production: a client, a launcher and a test are all one home
    from start to finish, and only a *server* ever serves somebody else's.
    """
    override = _HOME.get()
    return override if override is not None else data_dir()


def local_path(entry: str, base: Path | None = None) -> Path:
    """One path a caller wrote, with a relative one resolved in its home.

    **A relative path is the model's**, and its working directory is the data
    directory — where its own tools run, and where a path a tool printed is
    relative to.  A daemon's own working directory is `runtime/`, which this
    package documents as reconstructible and which holds none of a caller's
    files, so resolving a relative path there names a different file, or none
    at all.

    `expanduser` is part of the same rule: `~` is the person's home directory,
    and the process reading this is not the person.

    **A Windows drive-relative path is the base's or it is refused.**  `C:foo`
    is not absolute — it means "foo under the current directory on C:" — and
    the current directory on a drive is a process-global fact this daemon must
    not lend to a caller.  When the named drive is the base's, joining resolves
    it under the base, which is the caller's working directory; when it is
    another drive there is no honest answer, and it is refused rather than left
    to resolve against the daemon's own directory (the failure this function
    exists to prevent).

    **The base is the working directory a caller's paths are relative to**, and
    the home is the default.  A tool whose conversation works somewhere else —
    the media tools resolve against `work_dir(agent, subagent)` — names that
    directory here, so the rule stays one spelling rather than a copy per base.

    This is the one spelling of that rule.  The cabinet, the file tunnel and the
    media tools all take a path from a model, and two copies would be two answers
    to which file a caller named (`slife2.plugins.cabinet.server`,
    `slife2.plugins.file_tunnel.server`, `slife2.plugins.media.server`).
    """
    path = Path(entry).expanduser()
    if path.is_absolute():
        return path
    root = home() if base is None else base
    if path.drive and path.drive.casefold() != root.drive.casefold():
        anchor = "this home" if base is None else f"the working directory {root}"
        raise ValueError(
            f"{entry!r} is relative to drive {path.drive}, and {anchor} is on "
            f"{root.drive or 'another drive'} — write an absolute path"
        )
    return root / path


def home_key(root: str | Path | None = None) -> str:
    """One home's **canonical spelling — the first half of an identity**, not a path.

    Every per-home thing a shared process holds is a dictionary keyed by a home:
    an agent's loop, a tool catalogue, a family's section, an A2A mesh, a login.
    Those keys are asserted on, never opened, so the question is equality — and
    two spellings of one directory are not equal while being the same home.

    **A spelling is what a call carries.**  A client sends its `data_dir` exactly
    as it was named (`slife2.libs.plugin.audience.conversation_meta`), and the daemon
    that started with the same directory may have been handed the resolved
    spelling by the launcher (`launcher._argv`).  `D:\\Dev\\...` against
    `d:\\DEV\\...`, a junction, a symlink, a trailing `..`: each is one directory
    to the filesystem and two keys to a dict — so the second one builds a
    second loop, a second catalogue, a second mesh for one home.  What that
    costs is not a stale value but duplicate writers: two poll loops delivering
    one login's messages, two meshes holding one MQTT name and kicking each
    other off, a tool loaded into one catalogue and searched in another.

    Resolved at the *receiving* end and only for the key.  The path itself keeps
    the caller's spelling, because resolving a symlinked home would rewrite where
    an operator chose to point it; what this fixes is deciding whether two
    spellings are one thing.

    `None` (or `""`) is the ambient home, which is what a call that named none
    is served from.  This is not a path to hand to `open`: `home()` is that.
    """
    found = Path(root) if root else home()
    return str(found.resolve())


def agents_dir() -> Path:
    """Where every agent's own files live, in the home being served.

    Not safe to delete, and made on demand here rather than when the home is
    entered: a call that touches no agent's file — a `status`, a list of tools —
    should not create the directory it does not use.
    """
    path = home() / "agents"
    path.mkdir(parents=True, exist_ok=True)
    return path


def agent_dir(agent: str, subagent: str = "") -> Path:
    """One agent's directory: its conversation, its cabinet, its logins, its work.

    **A subagent's lives inside its parent's, in a directory that says so** —
    `agents/jack/subagents/researcher/`.  The nesting *is* the relationship: an
    agent's everything is one directory, so a subagent belongs to whoever made it
    by being underneath it, removing a subagent is removing a directory, and
    removing an agent takes its subagents with it.  That is `agents_dir`'s
    argument one level down, and the reason nothing has to hold a second record
    of who made whom.

    **`subagents/` rather than one more directory beside the agent's own**: the
    container is the whole of what that buys.  `agents/jack/` also holds
    `cabinet/`, `media/` and every fixed name this build has, so a subagent
    called `cabinet` would be *that directory* — and a name check in
    `subagent_create` (`slife2.plugins.agent.server`) is a convention somebody can
    go around.  One segment makes the collision impossible to express: a
    subagent's name is a name *inside* `subagents/`, and nothing else in this
    system writes there.

    It takes **both halves of the conversation id** because it is the one place that
    knows the layout: every per-agent path in this system is this function plus a
    file name, so the nesting is written once here rather than restated wherever
    a file happens to live.

    **Both names are sanitised here**, so that no caller has to remember to: they
    come off a command line and out of a model's tool call, and `..` is a
    directory too.  The sanitiser is reached inside `_agent_segment` and
    `subagent_path` because it lives in `slife2.libs.store.db` and `db` imports
    this module — a local import is what keeps one implementation of "a name fit
    to be a file", instead of a second copy in the leaf that cannot reach the
    first.  It is also what keeps a subagent *inside* its parent: the sanitiser
    refuses a name that reduces to `.` or `..`, so the last segment cannot climb
    out of the ones above it.

    **`agent_path` is the same answer without the `mkdir`**, for a read that must
    not create the directory it is asking about.
    """
    path = agent_path(agent, subagent)
    path.mkdir(parents=True, exist_ok=True)
    return path


def agent_path(agent: str, subagent: str = "") -> Path:
    """Where one conversation's directory is — **without making one**.

    `agent_dir`'s non-creating half, for the readers that ask about a name
    before using it: a transcript, a plan, a record.  `agents/` itself is still
    made (`agents_dir`), because that is the home's own container rather than a
    conversation, and the layout's one spelling lives there.
    """
    return (
        subagent_path(agent, subagent)
        if subagent
        else agents_dir() / _agent_segment(agent)
    )


def subagent_path(agent: str, subagent: str) -> Path:
    """Where one subagent's directory is — **without making one**.

    `agent_dir`'s subagent branch is this plus the `mkdir`, and the difference is
    load-bearing for the one caller that *asks* about a name before using it:
    `subagent_create` refuses a name that is already a directory, and a path builder
    that made the directory would answer its own question.

    `agents_dir(agent)` is in here rather than in each caller for the reason the
    layout is written down at all: a second place that spells `subagents/` is a
    second place to move a subagent with.
    """
    from slife2.libs.store.db import safe_agent_name

    return (
        agents_dir()
        / safe_agent_name(agent)
        / SUBAGENTS_DIR
        / safe_agent_name(subagent)
    )


def catalogue_db() -> Path:
    """The tool catalogue: one file, beside the agents rather than in one.

    **Not safe to delete**, and not an agent's: the catalogue is the tool *set*,
    which every conversation is served from, and a per-agent copy would be a copy
    to keep in step.  It follows the home rather than the process for the same
    reason the agents do: a hub serving two homes keeps the tool set each of
    them is configured with, and sharing one file between them would be one
    home's bookkeeping written into another's.
    """
    return agents_dir() / "tools.db"


def digest(text: str) -> str:
    """A short name for a long one, for a file that is named after it.

    A path is not a file name — it has separators and a drive letter — and
    neither is an endpoint or an agent's name, which are the other two callers
    (`slife2.libs.host.runtime`).  One function, because the three agree about
    what a name looks like and a second copy is a second length: sixteen hex
    characters is the number, and the only thing that makes it a *number* is
    that every file named this way shares it.

    Hex and not base64: these names are compared, printed in a `status` line and
    used as directory entries, and the one alphabet that is safe in all three
    without escaping is this one.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def register_home(root: Path | None = None) -> Path:
    """Record that this machine has a home at `root`, and answer its path.

    **Written by a client, read by a daemon, and never removed.**  A shared
    server serves every home on the machine, and the only way it can find the
    ones it is not currently talking to is to be told: the schedule plugin walks
    the ledgers of each home and the WeChat plugin its logins, and a schedule
    that fires while nobody is watching is the whole point of having one.  So an entry outlives the client that wrote it —
    a home whose directory is gone is skipped by `known_homes` — and the file's
    name is the digest of the path rather than the path, which is a directory
    tree and not a name.

    **A write that fails is raised, not logged.**  This is the one thing a client
    must do before it claims anything: a home nobody recorded is a home whose
    schedules never fire, whose logins are never resumed and whose peers are never
    answered — and every one of those looks like a feature that does not work
    rather than like a directory that could not be written.  So the failure is the
    client's, named where the fix is: the running server is the thing that loses
    the file, and it must not lose it quietly.

    **And it is written whole or not at all** (`_write_atomically`), because the
    client writing it is running while the daemons reading it are — every start
    rewrites this file, and a reader that caught the truncation would fail a
    start-up pass of its own.

    Raises:
        OSError: If the record cannot be written — an unwritable runtime
            directory, a full disk.  Nothing is degraded in its place: the
            failure is the answer.
    """
    target = (root or data_dir()).resolve()
    entry = homes_dir() / f"{digest(str(target))}.json"
    _write_atomically(entry, json.dumps({"home": str(target)}))
    return target


def replace_file(src: Path, dst: Path) -> None:
    """`os.replace`, waiting out a Windows reader that holds *dst* open.

    **A sharing violation is transient and the rename is right.**  On Windows
    `os.replace` raises `PermissionError` while another process has the
    destination open without delete sharing — every `read_text` of a record, a
    state file or the config holds it exactly that way for as long as the read
    takes.  Retrying briefly turns that race into a wait; a destination that is
    really locked still raises, at the deadline.  The caller's atomicity is
    untouched: nothing is published before this returns, and a copy that never
    returns is deleted by the caller like any other failed write.

    Elsewhere a `PermissionError` is the directory's refusal and no retry can
    change it, so only Windows waits.
    """
    deadline = time.monotonic() + _T.timeouts.storage.replace_wait
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if sys.platform != "win32" or time.monotonic() >= deadline:
                raise
            time.sleep(_T.timeouts.pacing.file_release)


def stage(path: Path, text: str, *, newline: str | None = None) -> Path:
    """Write *text* into a fresh temporary beside *path*, flushed and fsynced.

    **One mechanical half for the durable writes.**  The home registry, a
    server record, a client record, a state file and a cabinet mirror all
    publish by "write beside the target, rename onto it", and each had spelled
    the temp, the flush and the fsync for itself — one of them
    (`runtime._write_json_atomic`) without the fsync, and with a fixed `.tmp`
    name two writers could share.  What differs between the callers is the
    *policy* of a failed write — raise, or warn and answer `False` — and that
    stays with them; this is only the mechanism.

    `newline` is the open mode's own: a caller whose bytes are addressed (a
    cabinet mirror's line and character offsets are the output's own) passes
    `""` so the platform does not translate them.

    The caller renames the answer onto `path` with `replace_file` (or unlinks
    it).  A failure here leaves no temporary behind: the file it would have
    published was never complete, and the original is still exactly what it was.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline=newline) as handle:
            handle.write(text)
            # **The bytes reach the disk before the name does.**  `os.replace`
            # publishes whatever the file holds, and a crash in the window can
            # leave a zero-length record that `known_homes` refuses as damage.
            handle.flush()
            os.fsync(handle.fileno())
        return Path(tmp)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _write_atomically(path: Path, text: str) -> None:
    """Put *text* at *path* so a reader sees all of it or none of it.

    **This is written by a client on every start and read by daemons that are
    already up**, which is why it is not `write_text`.  A truncating write
    leaves the file empty for as long as it takes to write it back — the file is
    opened and emptied first, and the JSON arrives afterwards — and `known_homes`
    lets a `ValueError` out by design: a record it cannot read is a file to look
    at, not a home that is not there (SDD Appendix C).  So a daemon walking the
    registry in that window — the context store's lifespan pass (`turn_dbs`),
    the scheduler's poll (`schedule_dbs`), WeChat's resume — would fail its
    *start-up* pass on an empty file that was never damaged, only in flight: a
    server the launcher reports as FAILED and an exit 2 on a first start.

    The mechanics are `stage`'s; what is this caller's is that the failure is
    **raised**: `register_home`'s contract is that a home nobody recorded is the
    client's problem, where `runtime._write_json_atomic` warns and answers
    `False` for a record its caller may survive.
    """
    tmp = stage(path, text)
    try:
        replace_file(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def known_homes() -> list[Path]:
    """Every home a shared daemon should serve on this machine.

    **This process's own, and every home a client has recorded.**  The first is
    what makes a home work with nothing registered — a server started by hand in
    a directory nothing else knows about serves that directory — and the second
    is what lets one daemon serve the rest.

    A registered home whose directory has been deleted is *skipped*, and that is
    not a fallback: a home that is not there has nothing to serve, and the entry
    stays because deleting a directory is not an event this can observe.

    A record that cannot be **read** is the opposite case and raises.  Reading a
    damaged file as "no home here" would drop that home's schedules, logins and
    ledgers with nothing said — the deformation this codebase refuses everywhere
    else (SDD Appendix C: a failure is not a verdict).  One unreadable file in a
    machine's registry is a file to look at, named in the error.

    Raises:
        OSError, ValueError: A record that cannot be read or is not the shape
            this wrote.
    """
    found = {home().resolve()}
    for entry in sorted(homes_dir().glob("*.json")):
        raw = json.loads(entry.read_text(encoding="utf-8"))
        # **A record that parses but is not this record is the same damage.**
        # `json.loads(...)["home"]` answered a `{}` with `KeyError` and a `null`
        # with `TypeError` — neither in the `OSError, ValueError` contract every
        # caller guards, and both out of a daemon's start-up pass.  A string
        # `"home"` is refused too: `Path(str(...))` of a number is a path nobody
        # wrote.
        if not isinstance(raw, dict) or not isinstance(raw.get("home"), str):
            raise ValueError(
                f"{entry}: not a home record — expected a mapping with a string `home`"
            )
        path = Path(raw["home"])
        if path.is_dir():
            found.add(path)
    return sorted(found)


def homes_dir() -> Path:
    """Where the homes this machine has seen are recorded.  Safe to delete."""
    path = runtime_dir() / "homes"
    path.mkdir(parents=True, exist_ok=True)
    return path


#: The conversation store's own file name, spelt once.  Public where the other
#: two per-agent names below are private, because `slife2.libs.store.db.database_path`
#: *builds* this one while `slife2-context` *finds* them — the name is used on
#: both sides of that split, so a second spelling is a second thing to change.
TURNS_DB = "turns.db"


def turn_dbs() -> list[Path]:
    """Every conversation store on this machine: an agent's own, and its subagents'.

    **The pattern, named — and the name is the whole point.**  A
    `glob("*/*.db")` is not a description of the turn files at all:
    `schedule.db` sits in the same directory and matches it, so the pass would
    open the *scheduler's* ledger as a `TurnStore` and write the turn schema
    into it — two plugins sharing one SQLite file, which is the one thing
    `SDD` §8.1 says the file layout is for.  A suffix `*.db` means "a database";
    what is wanted here is "a conversation", and only the middle of the name
    says which.

    **Two places, and they are the ones `agent_dir` lays down**: the agent's
    conversation, then each subagent's own (`agents/jack/turns.db`,
    `agents/jack/subagents/researcher/turns.db`).  Enumerated rather than globbed
    recursively, because a recursion is a walk of *everything* under an agent —
    a cabinet's index, whatever a tool saved — and what is being looked for here
    is the one file whose name is `turns.db`, at the agent's own level or under
    `subagents/`.

    **Every home, not this process's** (`known_homes`), because the store
    reading these is shared: a context daemon serving two homes has to have
    opened the conversations of both.
    """
    found: list[Path] = []
    for root in known_homes():
        agents = root / "agents"
        if not agents.is_dir():
            continue
        for directory in sorted(agents.iterdir()):
            if not directory.is_dir():
                continue
            found.extend(sorted(directory.glob(TURNS_DB)))
            found.extend(sorted(directory.glob(f"{SUBAGENTS_DIR}/*/{TURNS_DB}")))
    return found


#: The ledger's own file name, spelt once: `schedule_db` builds a path from it
#: and `schedule_dbs` finds every one of them with it.
_SCHEDULE_DB = "schedule.db"


class Ledger(NamedTuple):
    """One agent's schedule ledger — **and the home it belongs to**.

    The pair travels together because the walker is the only thing that knows
    the second half: it comes from `known_homes`, and a caller handed a bare path
    could only guess it back out of the directory layout.  That is not a
    convenience.  A shared scheduler fires *every* home's ledgers
    (`schedule_dbs`), and everything it does with one — dispatching the run,
    handing the trigger to a window — has to be done **in that ledger's home**,
    because a home is a property of the request in front of a shared process
    (`in_home`) rather than of the process.  Dropping it here is what let a task
    written in one home be fired at another home's conversation — the failure
    this type exists to make unspellable.
    """

    home: Path
    path: Path


def schedule_dbs() -> list[Ledger]:
    """Every agent's ledger on this machine, each with the home it is in.

    **This is how one shared process finds the agents it serves.**  There is no
    registry of agents anywhere — a login, a conversation and a schedule all
    come into existence because somebody used one, and the directory they landed
    in is the record.  `slife2-wechat` reads the logins it wrote for the same
    reason, and `slife2.plugins.schedule.server`'s poll reads these.

    Every home, for the reason there is a registry of *homes* and none of
    agents: a ledger is found in the home it was written in, and a shared
    scheduler serves all of them — including the ones with nobody watching,
    which is what a schedule is for.
    """
    return [
        Ledger(home=root, path=path)
        for root in known_homes()
        for path in sorted((root / "agents").glob(f"*/{_SCHEDULE_DB}"))
    ]


def schedule_db(agent: str) -> Path:
    """One agent's scheduled-task ledger: `<agent>/schedule.db`.

    Beside `turns.db` rather than in a file of its own, for SDD §8.1's reason — an
    agent's state is a directory, and isolation is the filesystem rather than a
    `WHERE` clause — and **the file is also how the plugin finds agents**: it is
    one shared process serving every agent, so the poll loop walks
    `agents/*/schedule.db` exactly as `slife2-wechat` walks the logins it wrote.
    Whose ledger each one is comes from the `meta` row inside it, not from the
    directory, because a directory holds the *sanitised* agent name
    (`slife2.libs.store.db.safe_agent_name`) and the two differ for a name with a space or
    a slash in it.
    """
    return agent_dir(agent) / _SCHEDULE_DB


#: One member's durable approval inbox.  **The file's own name, spelt once**:
#: `a2a_inbox_db` writes it and `a2a_inbox_dbs` walks for it.
A2A_INBOX_DB = "a2a-inbox.db"


def a2a_inbox_db(agent: str, subagent: str = "") -> Path:
    """One member's durable approval inbox, in the member's own directory."""
    return (
        subagent_path(agent, subagent) if subagent else agent_dir(agent)
    ) / A2A_INBOX_DB


def a2a_inbox_dbs() -> list[Ledger]:
    """Every member's approval inbox on this machine, each with its home.

    The same road as `schedule_dbs`: a shared process finds the members it
    serves by walking every known home.  Both layouts are walked even though
    the remote network is the only writer today — a file a future build puts
    under a subagent is found rather than silently ignored.
    """
    found: list[Ledger] = []
    for root in known_homes():
        agents = root / "agents"
        for path in sorted(agents.glob(f"*/{A2A_INBOX_DB}")):
            found.append(Ledger(home=root, path=path))
        for path in sorted(agents.glob(f"*/{SUBAGENTS_DIR}/*/{A2A_INBOX_DB}")):
            found.append(Ledger(home=root, path=path))
    return found


#: The directory an agent's subagents live in, under the agent's own — spelt once
#: because two functions lay paths down with it (`agent_dir`, `turn_dbs`) and one
#: walks them (`subagent_dirs`).  **The name is the relationship and the reason
#: the layout is safe**: everything else under `agents/<agent>/` is a fixed name
#: this build writes (`cabinet/`, `media/`, `turns.db`), so a subagent called
#: `cabinet` would be *that* directory — and one segment makes that
#: unexpressible rather than something a name check has to catch.
SUBAGENTS_DIR = "subagents"

#: The file that makes a directory a subagent's.  Spelt once for the reason
#: `_SCHEDULE_DB` is: one function writes it and one walk finds them by it.
#: The file inside a subagent's directory that makes it one.  Public because a
#: removal deletes the *record* last (`slife2.plugins.agent.membership._remove_tree`)
#: and must not spell the name a second time.
SUBAGENT_RECORD = "subagent.yaml"
_SUBAGENT_YAML = SUBAGENT_RECORD


def work_path(agent: str, subagent: str = "") -> Path:
    """Where a conversation's private work lives — **without making it**.

    `work_dir` minus the `mkdir`, and the distinction is the same one
    `subagent_path` states: a read that asked where a conversation's files are
    would create the directory it is asking about, and a removed subagent's
    stale name would then come back as a directory with no record — blocked for
    `subagent_create` and untouchable for `subagent_remove`.

    **A subagent owns its work.**  A subagent is a persistent agent of the
    maker's, so its cabinet and media live under its own directory and are
    removed with it.  ``subagent=""`` is the maker's own conversation, which
    uses the agent's directory.

    The layout is `agent_path`'s — one directory is one answer, and the work
    name is what a caller asking about private files calls it by.
    """
    return agent_path(agent, subagent)


def work_dir(agent: str, subagent: str = "") -> Path:
    """The directory a conversation's private work lives in, made if needed.

    `agent_dir`'s answer under the work name (`work_path` says why the two
    names are one directory).
    """
    return agent_dir(agent, subagent)


def _agent_segment(agent: str) -> str:
    """One agent's directory name, sanitised — `agent_dir`'s other half.

    Imported inside for the reason `agent_dir` gives: `slife2.libs.store.db`
    imports this module, and a local import is what keeps one implementation of
    "a name fit to be a file".
    """
    from slife2.libs.store.db import safe_agent_name

    return safe_agent_name(agent)


def subagent_file(agent: str, subagent: str) -> Path:
    """The record that makes `<agent>/subagents/<subagent>/` a subagent: a file
    inside it.

    **The file is the record and the directory is the membership.**  There is no
    registry of subagents for the reason there is none of agents
    (`schedule_dbs`): an agent's subagents *are* the directories under
    `subagents/`, and what says which of them are subagents is a file in each —
    the way `wechat.yaml` says a login.

    **And the container is what the blast radius rests on.**  A directory without
    this file is not a subagent's, which is what keeps `subagent_remove` away
    from the agent's *own* directories — and those live one level up, beside
    nothing a subagent could be named, now that a subagent's name is a name
    inside `subagents/` (`agent_dir`).

    What it holds is the whole of what the subagent *is* — the model it runs on,
    the role it was made for, and when it was made — because that is the part of
    an agent's identity that is neither its conversation (elsewhere: `turns.db`
    beside this) nor its work (elsewhere again).  **The file is deleted with the
    directory**, which is what makes a subagent's settings as short-lived as the
    subagent: nothing else records them, so nothing has to be kept in step when
    one is removed.
    """
    # **A read must not make the directory it is reading.**  `agent_dir` mkdirs,
    # and this path is asked for by `read_subagent` and by `conversation` for
    # names that may be typos or stale: a `send_message(subagent="reserch")`
    # created `subagents/reserch/`, after which `subagent_create` refused the name
    # for ever as a "half-removed" directory and `subagent_remove` would not
    # delete it.  The writer's `statefile.write` makes its own parents.
    return subagent_path(agent, subagent) / _SUBAGENT_YAML


def subagent_dirs(agent: str) -> list[Path]:
    """One agent's subagents, as the directories that are theirs.

    A walk of `<agent>/subagents/*/` for the file `subagent_file` writes, which
    is `schedule_dbs`' shape and its reason: what belongs to an agent is found by
    looking, because nothing keeps a list of it.  Sorted, so a caller that
    answers a model with this — a roster — says the same thing twice running.

    **One agent's, not every home's**, because the only readers are that agent's
    own tools: a maker counting its subagents and a removal proving its target.
    Every other walk here spans every home (`known_homes`) because a shared
    daemon serves them all; this one is answering a call that already named an
    agent, and an agent belongs to one home.

    **A missing `subagents/` is no subagents**, and the glob is what says so: a
    path is not a directory until somebody makes one, and an agent that has never
    named a subagent has nothing to find.
    """
    found = agent_dir(agent) / SUBAGENTS_DIR
    return [path.parent for path in sorted(found.glob(f"*/{_SUBAGENT_YAML}"))]


#: The model's guide to its tools: the system-delivered file beside the config,
#: included in every system prompt.  Spelt once because the installer writes it
#: by this name and the prompt reads it by this name, and two spellings would be
#: a file the installer writes and the prompt never finds.
AGENTS_DOC = "AGENTS.md"


def agents_doc() -> Path:
    """The home's guide to the model's tools: `AGENTS.md` beside the config.

    **The system's deliverable, and required like the configuration.**  The
    system prompt every conversation opens with carries it, so a person can read
    what the model is told about its tools — but editing it is not supported:
    the installer ships the file with the project and a reinstall replaces it,
    as it replaces `skills/` and `jobs/`.  It sits beside `slife2.yaml` rather
    than inside the package so it is visible in the home and the installer can
    replace it without a build.

    The home's, not the process's, for the config's reason
    (`slife2.libs.host.config.find_config_path`): a shared agent server renders a
    prompt for the home the call came from, and the guide is part of that home.

    Not created here.  A caller asking where the guide goes is not about to
    write one, and an empty file where a guide should be would render an empty
    section rather than say what is missing; a home without it is refused where
    the prompt is rendered (`slife2.libs.turn.prompt._agents_md`).
    """
    return home() / AGENTS_DOC


def skills_dir() -> Path:
    """Where the skills live — one directory per skill, each with a `SKILL.md`.

    A **skill** is a playbook: a document the model reads on demand rather than
    a tool it calls, which is why this is a folder of files beside the config
    and not a section of it.  The file that names a skill and says what it is
    for is the skill's own frontmatter, so listing the skills is reading the
    directory rather than reading a list somebody has to keep in step.

    Created on the way out, like the other two, because a caller asking where
    skills go is about to put one there — and an empty directory is the honest
    answer to "which skills are installed" on a fresh install.

    The home's rather than the process's, like `agents_dir`: the playbooks a
    call is served from are the ones beside the config the caller is running.
    """
    path = home() / "skills"
    path.mkdir(parents=True, exist_ok=True)
    return path


def jobs_dir() -> Path:
    """Where code-defined jobs live — one `.py` file per job.

    A **job** is code the model wrote and the system made into a tool: unlike a
    skill there is no manifest beside it, because the function inside the file —
    its name, docstring and typed signature — *is* the tool's definition.  So the
    folder is the whole of the state, exactly as `skills/` is for playbooks.

    Created on the way out, like `skills_dir`, because a caller asking where jobs
    go is about to put one there; an empty folder is the honest answer to "which
    jobs are installed" on a fresh install.  The home's rather than the
    process's, for the same reason: the jobs a call is served from are the ones
    beside the config the caller is running.
    """
    path = home() / "jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path
