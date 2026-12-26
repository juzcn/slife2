"""slife2 — a terminal AI agent whose plugins are MCP servers.

The MCP servers are **shared infrastructure**.  ``slife2`` brings up the ones
its config needs and attaches to whatever is already running, so a second
instance is one command and no duplicate process appears.  They are daemons: a
client exiting never stops one.

``--agent NAME`` names the instance, and the name is an **identity**: it is
claimed once on the machine, so two live instances may not share one, and the
claim is by the name rather than by the data directory.  It buys no per-agent
port, process or config section — the servers are shared, and isolation, where it
is needed, belongs inside an MCP server rather than in the process layout.  The
name is passed through to the agent server for exactly that reason.

    slife2 [OPTIONS]          ensure the servers, then run the TUI
    slife2 status [OPTIONS]   what is running, and where
    slife2 down [OPTIONS]     stop the servers this config names
    slife2 logs [SERVER]      read a server's log, or list the logs there are
    slife2 probe [OPTIONS]    ask a running agent one task, and print its answer

Starting in a data directory **makes that home** (`slife2._open_home`,
`slife2._open_catalogue`): the directory is recorded, its `agents/` and `skills/`
are made, and the tool catalogue it is configured for is built — `agents/tools.db`,
by the hub, in one ask.  So a `--data-dir` an agent has been started in is a home
rather than a directory with a config in it, and one nobody has sent a message in
still has the tool set its `slife2.yaml` names.

`--headless` runs that first one with **no terminal**: the same window, the same
connections, the same servers, the same turns, and nothing drawn; the start-up
report is still printed.  What it is for is a machine nobody is sitting in
front of — the agent
stays reachable, because its window holds the mesh open for as long as this
process is up, so a peer can task it and be answered.  **Nothing else about the
agent changes**: an unattended agent is the same agent, and the only thing that
tells a *model* otherwise is its system prompt (`headless` in the template),
which is the lever for how it behaves.  `Ctrl+C` is the way out.

`slife2 probe --prompt …` is that peer's half in a command: it asks a running
agent one task over the peer network and prints the model's `task_response` —
the one-shot path, without a window of its own. `--channel agent-task` asks
through an agent task instead, and the task's delivered message is the answer;
`--channel tui` types the message into the agent's window, and the turn it
starts is the answer.

`--help` lists the options, and the flags may be written before or after the
command.  `--data-dir` is the one worth knowing about on its own: it decides
which home everything reads — its config, agents, skills, jobs and databases.
The runtime directory (records, locks, logs) is machine-wide and not under it.

`--lang` is the window's language, and **the window's only** (`slife2.libs.harness.i18n`):
the model never reads a translated string, the logs stay English whatever the
flag says, and the report this command prints as the servers come up is the
terminal's rather than the window's.  It overrides the language the OS reports,
which is what it is for — a Chinese window on a machine whose interface is
English.
"""

from __future__ import annotations

#: **The version, and it is the first thing this module defines.**  `slife2`'s own
#: package root is imported by everything under it, so a name here that something
#: deeper wants is an edge back into this file — and `slife2.libs.plugin.protocol`
#: wants exactly one: `serve` writes it into the record that says which build a
#: daemon is.  Defined after the imports below, that read depends on nothing
#: imported while this module's body ran ever reaching `protocol.py`; defined
#: first, there is no order to get wrong.
__version__ = "0.8.0"

import argparse
import json
import signal
import sys
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import truststore

from slife2.helpers import timeouts as _T
from slife2.helpers.clock import now as clock_now
from slife2.helpers.console import flush_console_input
from slife2.libs.host.config import (
    A2A_SERVER_NAME,
    DEFAULT_AGENT,
    REMOTE,
    Config,
    ConfigError,
    ModelSettings,
    add_a2a_broker_argument,
    apply_a2a_broker,
    find_config_path,
    load,
    post_reference,
    post_refusal,
)
from slife2.libs.host.paths import (
    add_data_dir_argument,
    agent_path,
    agents_dir,
    apply_data_dir,
    jobs_dir,
    register_home,
    skills_dir,
)

if TYPE_CHECKING:  # the client imports fastmcp; this module stays UI-free
    from slife2.clients.toolclient import ToolCounts

#: **The OS trust store, for every TLS client this package starts.**  The
#: provider SDKs, the MCP client, media and the tunnels all verify against
#: certifi by default, and certifi is a bundle that can lag — or be narrower
#: than — the CA set the machine actually uses.  A task container's curl and apt
#: trusted a provider's chain while the venv's certifi did not, which failed an
#: embeddings call that was reachable.  Injected once here, so every process the
#: package starts trusts what the machine trusts.
truststore.inject_into_ssl()

#: The subcommands, and what happens when none is named.
_RUN = "run"
_COMMANDS = (_RUN, "status", "down", "logs", "probe")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse the command line.

    The subcommand is an ordinary optional positional, so argparse matches it
    wherever it appears: `slife2 status --data-dir D` and
    `slife2 --data-dir D status` are the same invocation — and the flag is worth
    having on `status` and `down`, which are exactly the commands someone reaches
    for when the data directory is not the default one.

    Letting argparse own it also means an unknown command is a usage error
    naming the ones that exist, rather than a word silently treated as a flag.

    **And a flag is spelled the way it is written down**, which is
    `allow_abbrev=False` — argparse's default is the opposite, and it is worth
    knowing exactly what it buys and costs.  A prefix of a long option is taken
    for that option when it is unambiguous, so `--headles` (a missing `s`) was
    not a typo anybody was told about: it *was* `--headless`, and the stack came
    up as though it had been asked for.  The cost of refusing is that a spelling
    somebody has got used to stops working; what it buys is that a typo is a
    usage error naming the flags rather than a command that ran, and that an
    abbreviation which is unambiguous **today** cannot be broken by a longer flag
    added beside it later — `--keep` would be two flags the day anything else
    starts with those letters, and nobody would have been told to stop typing it.
    """
    rest = list(sys.argv[1:] if argv is None else argv)

    parser = argparse.ArgumentParser(
        prog="slife2",
        # Deliberately does not enumerate the commands: the positional below
        # already lists them from `_COMMANDS`, and a second copy here is one
        # more place for the list to be wrong.
        description=(
            "Terminal AI agent. Starts the MCP servers it needs and shares any "
            "that are already running."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "command",
        nargs="?",
        default=_RUN,
        choices=_COMMANDS,
        help="what to do (default: run the TUI)",
    )
    parser.add_argument(
        "server",
        nargs="?",
        default="",
        metavar="SERVER",
        help="which server's log to read (logs only; omit to list the logs)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="print the version and exit",
    )
    # Shared with the servers' own parsers: the flag means the same thing in
    # both, and `slife2.libs.host.paths` is where the directory it names is defined.
    add_data_dir_argument(parser)
    # And the one flag that overrides a *config* value, for the one setting whose
    # useful case is somebody else's: a broker to join for a session rather than
    # a file to edit for every session (`slife2.libs.host.config.A2ASettings`).
    add_a2a_broker_argument(parser)
    parser.add_argument(
        "--post",
        default=None,
        metavar="POST.PROFILE",
        help=(
            "take this organization post for the run, as post.profile "
            "(for example coder.dev); without --post the run is classic"
        ),
    )
    parser.add_argument(
        "--agent",
        # None until the validation below has seen it: a flag that was written
        # is a flag the command must honour, and the default would hide the
        # writing of it (`--agent` on `status` does nothing there).
        default=None,
        help=(
            "the name this instance runs under, or the agent a probe asks "
            f"(default: {DEFAULT_AGENT})"
        ),
    )
    parser.add_argument(
        "--url", default=None, help="override the agent server's endpoint"
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "which model to start with, as provider/model "
            "(default: the config's `default`)"
        ),
    )
    parser.add_argument(
        "--lang",
        default=None,
        choices=("en", "zh"),
        help=(
            "the window's language, overriding the one the OS reports "
            "(default: detected)"
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print `status` as JSON (status only)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="stop the shared servers even when another client is using them (down only)",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="the task to ask a running agent (probe only)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "how long to wait for the task's answer "
            f"(probe only; default: {_T.timeouts.deliver.probe:.0f})"
        ),
    )
    parser.add_argument(
        "--channel",
        choices=("a2a", "agent-task", "tui"),
        default=None,
        help=(
            "which road a probe asks on: the A2A peer network, an agent task's "
            "delivered answer, or the window's own turn (probe only; default: a2a)"
        ),
    )
    parser.add_argument(
        "--lines",
        "-n",
        type=int,
        default=None,
        metavar="N",
        help="how many log lines to show; 0 shows the whole log (logs only; default: 50)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="show every configured server's log, with a header for each (logs only)",
    )
    parser.add_argument(
        "--keep-servers",
        action="store_true",
        help=(
            "leave the MCP servers running after this instance exits. By "
            "default the last instance to exit stops the ones it started"
        ),
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help=(
            "run without a terminal: the same window, the same servers, the "
            "same turns, nothing drawn"
        ),
    )
    args = parser.parse_args(rest)
    # **A flag that would otherwise do nothing is a usage error.**  `--json`
    # on `run`, `--force` on `status` and a server name on `down` are not
    # harmless extras: each reads as an instruction this command does not
    # carry out.
    if args.json and args.command != "status":
        parser.error("--json only applies to `status`")
    if args.model and args.command != _RUN:
        parser.error("--model only applies to `run`")
    if args.url is not None and args.command != _RUN:
        parser.error("--url only applies to `run`")
    if args.headless and args.command != _RUN:
        parser.error("--headless only applies to `run`")
    if args.post is not None and args.command != _RUN:
        parser.error("--post only applies to `run`")
    if args.keep_servers and args.command != _RUN:
        parser.error("--keep-servers only applies to `run`")
    if args.agent is not None and args.command not in (_RUN, "probe"):
        parser.error("--agent only applies to `run` and `probe`")
    if args.force and args.command != "down":
        parser.error("--force only applies to `down`")
    if args.prompt is not None and args.command != "probe":
        parser.error("--prompt only applies to `probe`")
    if args.timeout is not None and args.command != "probe":
        parser.error("--timeout only applies to `probe`")
    if args.timeout is not None and args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.channel is not None and args.command != "probe":
        parser.error("--channel only applies to `probe`")
    if args.server and args.command != "logs":
        parser.error("a server name only applies to `logs`")
    if args.lines is not None and args.command != "logs":
        parser.error("--lines only applies to `logs`")
    if args.all and args.command != "logs":
        parser.error("--all only applies to `logs`")
    if args.all and args.server:
        parser.error("--all and a server name cannot be combined")
    if args.lines is not None and args.lines < 0:
        parser.error("--lines must be 0 or more (0 shows the whole log)")
    if args.lines is None:
        args.lines = 50
    if args.agent is None:
        args.agent = DEFAULT_AGENT
    apply_data_dir(args)
    apply_a2a_broker(args)
    return args


def _duration(seconds: float) -> str:
    """How long something took, in the unit a person reads it in.

    The same rule the transcript uses for a tool call (`slife2.tui.widgets`),
    and deliberately not the same code: that one is handed milliseconds and
    lives in a module that imports Textual, which this one must not — the CLI
    keeps `slife2.libs.host.config` and the servers importable without pulling in a UI.
    """
    if seconds < 1.0:
        return f"{seconds * 1000:.0f}ms"
    return f"{seconds:.1f}s"


def _report(
    prefix: str, name: str, url: str, detail: str, seconds: float = 0.0
) -> None:
    """One line of the startup report — and the time, when there is one.

    `seconds` is zero for the readings that are not a wait: `status` and `down`
    look at what a server is rather than making it anything, and a `0ms` on
    every line of those two would be a column of numbers about nothing.

    The time is right-aligned in a field of its own so the *numbers* line up on
    a start where every line is `started` or every line is `reusing` — which is
    all of them, on the two paths anyone reads this on.  That is what makes the
    outlier visible: the one that took twelve seconds is the one whose column
    does not match the other nine.
    """
    time_column = f"  {_duration(seconds):>6}" if seconds else ""
    print(f"  {name:<14} {url:<28} {prefix}{detail}{time_column}".rstrip())


def _write_tui_crash(agent: str, text: str) -> None:
    """Keep a window's dying traceback where the flooded terminal cannot lose it.

    The terminal is the one stream a window writes to, and a crash can leave it
    flooded or already restored to the shell.  One file per agent, appended, so
    a repeat is visible rather than overwritten.
    """
    path = agent_path(agent) / "tui-crash.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(f"\n{clock_now()} {agent} window crashed\n{text}\n")
    except OSError as exc:
        print(
            f"slife2: could not write the window crash to {path}: {exc}",
            file=sys.stderr,
        )


def _broker_not_honoured(config: Config) -> int:
    """`--a2a-broker` named a broker this command cannot put the mesh on.

    **A failure rather than a line, because the other outcome is a mesh silently
    on the wrong broker.**  A broker is where a process's MQTT sessions point,
    and the process holding them is the a2a server: one that is already running
    was started with some address, and this command did not choose it.  Carrying
    on would hand a model `peer_agent_*` tools that answer, peers that answer, and a
    broker nobody asked for — the "feature that quietly does nothing" this
    project refuses everywhere else, and the one way this flag can fail that
    looks like success.

    Two rather than a traceback, for `_ensure`'s reason: nothing has been drawn
    yet, and the fix is one of two words in a shell.
    """
    print(
        f"slife2: --a2a-broker {config.peer_agent.address} cannot be honoured: the a2a "
        f"server is already running, and a mesh is on the broker it was started "
        f"with.\n"
        f"  Stop it with `slife2 down` and start again, or drop the flag to use "
        f"the running one.",
        file=sys.stderr,
    )
    return 2


def _ensure(config: Config, config_path) -> int:
    """Bring up what is missing, and report each server as it lands.

    **Printed per server, not at the end.**  `ensure_all` is a generator, and
    what that buys is not decoration: bringing one up blocks for a second or two
    and there are ten of them, so a report held back to the end is ten to twenty
    seconds of blank screen — and, when something is stuck, no way at all to see
    *which* server it is stuck on.  Printed as they land, the last line is that
    answer.

    Returns 0 when every server is usable, 2 otherwise — 2 rather than a
    traceback or a degraded TUI, because at this point nothing has been drawn
    and a two-line explanation is strictly more useful than a terminal that can
    never connect.
    """
    from slife2.libs.host.launcher import Status, ensure_all

    started = time.monotonic()
    failed = []
    count = 0
    #: Whether the mesh is answering from a process *this command* started.  A
    #: broker is a property of a process's connection and not of a call, so a
    #: server that was already up is on whatever broker it was started with —
    #: and `--a2a-broker` can only be honoured by the command that starts one.
    mesh_is_ours = True
    for outcome in ensure_all(config, config_path=config_path):
        count += 1
        if outcome.ok and outcome.status is not Status.STARTED:
            if outcome.spec.expected_name == A2A_SERVER_NAME:
                mesh_is_ours = False
        if outcome.status is Status.STARTED:
            _report(
                "starting -> ",
                outcome.spec.name,
                outcome.spec.url,
                "started",
                outcome.seconds,
            )
        elif outcome.ok:
            _report(
                "running  -> ",
                outcome.spec.name,
                outcome.spec.url,
                f"reusing ({outcome.detail})" if outcome.detail else "reusing",
                outcome.seconds,
            )
        else:
            _report(
                "FAILED   -> ",
                outcome.spec.name,
                outcome.spec.url,
                # `.value` and not the member: `Status` is a plain `Enum`, so
                # `str` of it is `Status.CONFLICT` — which is what this line
                # said until the timing work put a reader next to it.  Its two
                # siblings below and in `_status` have always used the value.
                outcome.status.value,
                outcome.seconds,
            )
            failed.append(outcome)

    # The sum is not the same number as the parts: it includes the walking
    # between the servers and the locks, which is what a person waiting is
    # actually waiting for.
    plural = "" if count == 1 else "s"
    print(f"  {count} server{plural} in {_duration(time.monotonic() - started)}")

    if config.peer_agent.overridden and not mesh_is_ours:
        return _broker_not_honoured(config)

    if failed:
        print("\nslife2: could not start:", file=sys.stderr)
        for outcome in failed:
            print(f"  {outcome.spec.name}: {outcome.status.value}", file=sys.stderr)
            if outcome.detail:
                for line in outcome.detail.splitlines():
                    print(f"    {line}", file=sys.stderr)
        return 2
    return 0


def _open_catalogue(config: Config) -> ToolCounts | None:
    """Make this home's tool catalogue, report it, and answer both its counts.

    **A home is formed when an agent starts in it**, and `agents/tools.db` is the
    part of that this process cannot write itself: the hub is the file's one
    writer, so the ask that makes it is `list_tools` — the call a turn makes —
    sent once before the window opens
    (`slife2.libs.host.launcher.open_catalogue`).

    **Both counts are returned rather than only printed**, because the status
    bar wants them before a turn exists: the window opens on the same pair the
    start-up line names, and `ToolsCounted` keeps it current afterwards.  `None`
    is a distinct value rather than a pair of zeros: a catalogue that could not
    be built is not a catalogue with no tools, and a bar showing `0/0` would say
    the wrong one.

    Printed for `_ensure`'s reason: this is a step that takes a second, and a
    start-up report that goes quiet while it runs is a report that cannot say
    which step is slow.  `_report`'s columns are the servers' and this line is
    not one, which is what the empty prefix says.

    **Failure is not degraded**, and it is the same answer as a server that would
    not come up: a hub that cannot say what the model may call is this system come
    apart, and a window opened against it fails its first turn instead — later,
    and with less to go on.  Two rather than a traceback, for `_ensure`'s reason.
    A `ToolError` is caught beside a `ConnectionError` because the hub's
    *refusal* is an operational answer too — a home this machine cannot serve —
    where a programming error (this being called with a loop already running)
    is still a traceback rather than a start-up message about the catalogue.
    """
    from fastmcp.exceptions import ToolError
    from mcp.shared.exceptions import MCPError

    from slife2.libs.host.launcher import open_catalogue
    from slife2.libs.host.paths import catalogue_db

    started = time.monotonic()
    try:
        counts = open_catalogue(config)
    except (ConnectionError, ToolError, MCPError) as exc:
        # A `ConnectionError` is a hub that could not be reached or read; a
        # `ToolError` is the hub refusing the call — the home named by this
        # instance is not a path on the machine that would serve it (a Windows
        # client attached to a WSL server, say); an `MCPError` is the MCP
        # client's own timeout or JSON-RPC failure, which the run budget can
        # produce on a cold catalogue.  All three are start-up answers, not
        # tracebacks; the message names the fix.
        print(f"slife2: the tool catalogue could not be built: {exc}", file=sys.stderr)
        return None
    _report(
        "",
        "catalogue",
        str(catalogue_db()),
        f"{counts.loaded}/{counts.total} tool(s)",
        time.monotonic() - started,
    )
    return counts


def _open_home() -> None:
    """Make this data directory a home the whole machine can serve.

    **Two statements, and a home needs both.**  The directory is recorded,
    because the servers this machine is running are one set shared by every home
    (`slife2.libs.host.launcher._reuse`) and the only way a daemon can find the
    ledgers, logins and catalogues of a home nobody is sitting in front of is to
    be told which directories exist (`slife2.libs.host.paths.known_homes`).  And
    **the home's own shape is made** — `agents/`, `skills/` and `jobs/`, the
    parts of it that are not the config — because a client that has started an
    agent here and left no trace of it is a directory that looks like a mistake,
    while every file the agent wrote went to the home the servers happened to be
    started from.

    One shape for a home and not half of one: `agents/` starts empty because no
    agent by a name this client did not use has anything in it, `skills/` starts
    empty because the playbooks are a *person's* — copied in beside
    `slife2.yaml`, exactly as the config is, and generated by no run — and
    `jobs/` starts empty because code the model has not written yet is the same
    answer.  An empty directory is that answer rather than a fault, and it is
    the same answer `skills_dir`/`jobs_dir` give a fresh installation.

    Not done for `status` and `down`: they read what is running rather than
    putting anything anywhere, and a home enrolled by somebody asking a question
    would be enrolled for good.
    """
    register_home()
    agents_dir()
    skills_dir()
    jobs_dir()


def tui_url(config: Config, override: str | None = None) -> str:
    """Where the TUI connects: the agent server.

    **Not a model server.**  There are two kinds of endpoint in this system and
    they are one word apart in the config — `servers.agent` and a provider's
    `server` — which is exactly how they get swapped.  Connecting to a model
    server fails with "not a slife2 agent server", because that server answers
    `stream_chat` and has never heard of `send_message`.

    Named and separate so the choice can be asserted on rather than read out of
    a long `main`.
    """
    return override or config.server("agent").url


def control_url(config: Config) -> str:
    """Where the window attaches to be handed messages from other channels.

    **And the naming is a trap worth walking into slowly**: `tui_url` above is the
    *agent* server this window connects to, and this is the `tui` plugin the
    window connects to as well — two addresses, two directions, and the word
    `tui` in both because in both cases it is the terminal that is at one end.

    It is a `servers:` entry rather than a section of its own
    (`slife2.plugins.tui.server`), so it is started, probed and stopped with everything
    else, which is what `_ensure` and `_down` get for free.
    """
    return config.server("tui").url


def task_url(config: Config) -> str:
    """Where the window lists and watches agent tasks, or `""` when absent.

    **The config loader seeds every plugin's `servers:` row**, so a loaded
    config always has one; the empty answer is for a hand-built `Config` (a
    test, an embedding) and is what the app reads as "do not ask", the same way
    `mesh_url`'s empty is "not on the mesh".  The window still offers its
    subagents under `Ctrl+O` when there is no task server to ask.
    """
    try:
        return config.server("agent-task").url
    except ConfigError:
        return ""


def servers_url(config: Config) -> str:
    """Where the window reads what the tool servers are doing, or `""` when absent.

    **The hub's address, because the answer is the hub's.**  `servers` is the
    same tool the model has for "why is my tool missing"; the window reads it
    for the status bar's fraction rather than keeping a second account of which
    server is up.  A hand-built config answers `""`, which the app reads as "do
    not ask" — `task_url`'s convention, not an error.
    """
    try:
        return config.server("toolhub").url
    except ConfigError:
        return ""


def mesh_url(config: Config) -> str:
    """Where the window puts its agent on the A2A mesh, or `""` for not on one.

    **`""` is the whole of what "not on the mesh" means here**, and it is the
    config's own switch rather than a second one (`slife2.libs.host.config.A2ASettings`: a
    machine with no `peer_agent:` section is a machine that is not on the mesh).  So the
    empty string is returned for an absent section and the window then holds
    nothing and draws nothing — rather than holding a call to a plugin that would
    answer "this machine is not on the A2A mesh" every two seconds, which reads
    as a fault rather than as a setting.

    **The plugin key, and not the identity** — two names apart, and looking up
    the wrong one is a `ConfigError` before anything starts.  `peer-agent` is
    what `servers:` files this address under (`REMOTE.plugin_key`, in
    `slife2.libs.host.config.LOCAL_SERVERS`); `slife2-a2a` is what the *server*
    answers to, which is what `slife2.tui.client` proves it reached
    (`open_server(name=…)`) and has never been a key in that table.
    `control_url` above is `"tui"` for the same reason.
    """
    return config.server(REMOTE.plugin_key).url if config.peer_agent.configured else ""


def tui_model(config: Config, reference: str = "") -> tuple[str, ModelSettings]:
    """Which model the window starts on, and what that model is.

    Two values out of one lookup, and the second is the reason this is a
    function.  Everything the status bar says about the model — how full the
    conversation is, whether it reasons, whether it can be shown a picture — is
    a field of the model's *own* config entry, so the bar can only render what
    this returns.

    Separate for the reason :func:`tui_url` is: assembled inside `main`, these
    are values nothing can assert on.  The reference is built here too rather
    than at the call site because `--model` may name a bare provider, and the
    wire wants `provider/model`.
    """
    name, _, model = config.resolve(reference)
    return f"{name}/{model.model}", model


def _broker_settings(config: Config) -> list[Any]:
    """Every broker this config says it is on, one per address.

    **Both networks may be configured, and each has its own address.**  The
    local server starts `subagent.network`'s broker; reading only `peer_agent`
    here left a local-only config's broker invisible to `status`, `down` and
    `logs`.  The same address named by both sections is one broker, so it is
    returned once.
    """
    from slife2.plugins.a2a.broker import log_url

    found: list[Any] = []
    seen: set[str] = set()
    for settings in (config.peer_agent, config.subagent.network):
        if not settings.configured:
            continue
        url = log_url(settings)
        if url in seen:
            continue
        seen.add(url)
        found.append(settings)
    return found


def _broker_row(settings: Any) -> dict[str, Any]:
    """One broker's row, read the way `down` reads it.

    The broker is the one daemon the launcher does not start, so `statuses`
    cannot see it: a record proves the process is ours, and a port that
    answers proves there is a broker at all.  One row per address — both
    networks may name one (`_broker_settings`), and a dead second broker is
    a fact the report owes the reader, not a silence.
    """
    from slife2.libs.host.runtime import (
        DamagedRecord,
        log_path,
        read_record,
        same_process,
        tcp_listening,
    )
    from slife2.plugins.a2a.broker import BROKER_NAME, log_url

    url = log_url(settings)
    listening = tcp_listening(settings.broker_host, settings.broker_port)
    try:
        record = read_record(url)
    except DamagedRecord as exc:
        # **Damage is not "not running".**  The broker's record cannot be read;
        # the row says so and is not usable, rather than hiding the repair
        # behind a state that reads as an ordinary stop.
        return {
            "name": BROKER_NAME,
            "url": url,
            "state": "unknown",
            "status": str(exc),
            "ok": False,
            "log": str(log_path(url)),
        }
    if listening is None:
        state, status, ok = "unknown", "unknown - the address did not resolve", False
    elif listening:
        state, ok = "running", True
        if record is not None and same_process(record):
            status = f"running (pid {record.pid}, since {record.started_at})"
        else:
            status = "running (not started by slife2)"
    else:
        state, status, ok = "not_running", "not running - nothing is listening", False
    row: dict[str, Any] = {
        "name": BROKER_NAME,
        "url": url,
        "state": state,
        "status": status,
        "ok": ok,
        "log": str(log_path(url)),
    }
    if record is not None:
        row["pid"] = record.pid
        row["started_at"] = record.started_at
    return row


def _status_row(outcome: Any) -> dict[str, Any]:
    """One server as the JSON answer describes it."""
    from slife2.libs.host.runtime import log_path

    record = outcome.record
    row: dict[str, Any] = {
        "name": outcome.spec.name,
        "url": outcome.spec.url,
        "state": outcome.status.name.lower(),
        "status": outcome.status.value,
        "ok": outcome.ok,
        "detail": outcome.detail,
        "log": str(log_path(outcome.spec.url)),
    }
    if record is not None:
        row["pid"] = record.pid
        row["started_at"] = record.started_at
        row["version"] = record.version
    return row


def _status(config: Config, *, as_json: bool = False) -> int:
    """Report what every configured server and broker is doing.

    The exit code is the answer a script needs: zero only when every row is
    usable.  A human-readable status and a machine-readable one are one read of
    the same outcomes.
    """
    from slife2.libs.host.config import warnings as config_warnings
    from slife2.libs.host.launcher import Status, statuses

    outcomes = list(statuses(config))
    brokers = [_broker_row(settings) for settings in _broker_settings(config)]
    # **A configuration fact that moved the ports or lost the log detail.**
    # These are the degrades that would otherwise only reach a daemon log;
    # `status` is the command whose whole job is saying what is actually in
    # force.
    warnings = config_warnings()
    failed = sum(1 for outcome in outcomes if not outcome.ok)
    failed += sum(1 for row in brokers if not row["ok"])
    total = len(outcomes) + len(brokers)

    if as_json:
        print(
            json.dumps(
                {
                    "ok": failed == 0,
                    "servers": [_status_row(outcome) for outcome in outcomes],
                    # **A list, and the human report below is the same list**:
                    # both networks may name a broker, and a JSON consumer owes
                    # every row — not the first — just as the exit code counts
                    # every row.
                    "brokers": brokers,
                    "warnings": warnings,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if failed == 0 else 2

    for outcome in outcomes:
        record = outcome.record
        suffix = str(outcome.status.value)
        if outcome.status in (Status.RUNNING, Status.UNMANAGED) and record:
            suffix += f" (pid {record.pid}, since {record.started_at})"
        elif outcome.status is Status.UNMANAGED:
            suffix += " (not started by slife2)"
        if outcome.detail:
            suffix += f" - {outcome.detail}"
        _report("", outcome.spec.name, outcome.spec.url, suffix)
    for row in brokers:
        _report("", row["name"], row["url"], row["status"])
    for warning in warnings:
        print(f"slife2: warning: {warning}", file=sys.stderr)
    if failed:
        print(
            f"\nslife2: {failed} of {total} server(s) are not usable",
            file=sys.stderr,
        )
        return 2
    return 0


@contextmanager
def _uninterruptible() -> Iterator[None]:
    """Hold off Ctrl+C while a stop that has been asked for runs to its end.

    **The window's Ctrl+C is a key; the second half of a double press is the
    same request arriving again.**  `SlifeApp.action_interrupt` quits on the
    first press, Textual hands the terminal back to the console a moment later,
    and the following press is a real `SIGINT` by then — delivered while this
    process is stopping the shared servers, inside the `finally` the app's
    `except KeyboardInterrupt` does not cover.  Unhandled it prints a traceback
    over an exit somebody asked for and abandons the stop halfway.

    **Swallowed rather than obeyed**, because the stop is what that press was
    asking for: there is nothing left to cancel, only work to finish, and every
    process it stops has its own grace period (`launcher.terminate`) rather
    than an unbounded wait.  The previous handler is restored afterwards, so a
    caller that comes back — `slife2 down` is one — leaves the process as it
    found it.
    """
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


@_uninterruptible()
def _down(config: Config, *, force: bool = False, everything: bool = False) -> int:
    """Stop the servers this config names, and the broker.

    **A stop that has begun is not cancelled.**  `main` guards its own exit;
    this guards the same act for `slife2 down`, where an interrupted stop would
    leave the stack half stopped.  `_uninterruptible` states why.

    **A stop is not a broadcast.**  The servers are shared, so another live
    client is another conversation with a turn in flight; `down` refuses while
    one exists and asks for `--force`.  The last client out reaches here with
    `others_running()` already empty, which is why the normal exit path needs no
    flag — and passes `everything=True`, because "the last client" is the
    *machine's*, and a daemon another config started is still one to stop.
    """
    from slife2.libs.host.launcher import Status, others_running, stop

    others = others_running()
    if others and not force:
        print(
            "slife2: other clients are using the shared servers; stop them only "
            "with `slife2 down --force` (their turns would be interrupted):",
            file=sys.stderr,
        )
        for record in others:
            print(
                f"  pid {record.pid}, agent {record.agent or '(unknown)'}",
                file=sys.stderr,
            )
        return 2

    outcomes = list(stop(config, everything=everything))
    failed = False
    anything = False
    for outcome in outcomes:
        if outcome.status is Status.STOPPED:
            anything = True
            _report(
                "", outcome.spec.name, outcome.spec.url, outcome.detail or "stopped"
            )
        elif outcome.status is not Status.NOT_RUNNING:
            # **Anything reported is something running** — failed to stop,
            # running but not ours, in conflict — so "nothing running" after
            # these lines would contradict the line above it.  The flag used to
            # be set by STOPPED alone, and a `down` that could not stop a
            # server ended by telling the operator nothing was there.
            anything = True
            _report(
                "",
                outcome.spec.name,
                outcome.spec.url,
                outcome.detail or str(outcome.status.value),
            )
        if outcome.status is Status.FAILED:
            failed = True
    # **And the broker, which is the one daemon here the launcher does not
    # start.**  It has no module to launch and no MCP identity to check — the
    # a2a plugin brings one up when the mesh is wanted (`slife2.plugins.a2a.broker.ensure`)
    # — so it is not in `specs` and `stop` never sees it.  What it does have is a
    # record of what was started, written by whoever started it, which is what
    # makes stopping it here the same act as stopping every other daemon, and
    # what keeps a broker *slife2 did not start* out of it: no record, no
    # signalling.  A stack going away is exactly the moment it should, since the
    # alternative is a machine left holding a broker nobody is using.
    from slife2.libs.host.runtime import DamagedRecord
    from slife2.plugins.a2a.broker import BROKER_NAME, log_url, stop_failed
    from slife2.plugins.a2a.broker import stop as stop_broker
    from slife2.plugins.a2a.broker import stop_url as stop_broker_url

    targets: list[tuple[str, Any | None]] = [
        (log_url(settings), settings) for settings in _broker_settings(config)
    ]
    if everything:
        # **The broker records are the machine's list too.**  A last client whose
        # own config is not on a mesh must still stop a broker another config
        # started; one left running is an orphan at a port the next start
        # adopts without owning.
        from slife2.libs.host.runtime import records

        known = {url for url, _settings in targets}
        found, damaged = records()
        targets += [
            (record.url, None)
            for record in found
            if record.url.startswith("mqtt://") and record.url not in known
        ]
        # **A damaged record may name a broker nobody can stop.**  It is reported
        # and the take-down still stops every readable one; the exit code says
        # the sweep was not whole.
        for damage in damaged:
            failed = True
            print(f"slife2: {damage}", file=sys.stderr)
    for url, settings in targets:
        try:
            said = (
                stop_broker(settings) if settings is not None else stop_broker_url(url)
            )
        except DamagedRecord as exc:
            # A broker record this build cannot read is damage: the broker may
            # be live and unmanageable, so the row fails with the path and the
            # rest of the take-down goes on.
            anything = True
            failed = True
            _report("", BROKER_NAME, url, str(exc))
            continue
        if said:
            anything = True
            _report("", BROKER_NAME, url, said)
            if stop_failed(said):
                failed = True
    if not anything:
        print("nothing running")
    return 2 if failed else 0


def _log_targets(
    config: Config,
) -> list[tuple[str, str, Path, tuple[str, ...]]]:
    """Every log a person might want, with the names that address it.

    A server is addressed by the name `status` prints, by the MCP name it
    advertises, and — for a model backend — by its bare protocol key.  The
    broker is `a2a-broker` and `broker`.
    """
    from slife2.libs.host.launcher import specs
    from slife2.libs.host.runtime import log_path

    targets: list[tuple[str, str, Path, tuple[str, ...]]] = []
    for spec in specs(config):
        aliases = {spec.name, spec.expected_name}
        if ":" in spec.name:
            aliases.add(spec.name.split(":", 1)[1])
        targets.append(
            (spec.name, spec.url, log_path(spec.url), tuple(sorted(aliases)))
        )
    from slife2.plugins.a2a.broker import BROKER_NAME, log_url

    for index, settings in enumerate(_broker_settings(config)):
        url = log_url(settings)
        # The first broker also owns the bare word `broker`; a second one is
        # addressed by its name, which `_log_target` then reports as ambiguous
        # when both configured — the honest answer for a word with two logs.
        aliases = (BROKER_NAME, "broker") if index == 0 else (BROKER_NAME,)
        targets.append((BROKER_NAME, url, log_path(url), aliases))
    return targets


def _log_target(
    targets: list[tuple[str, str, Path, tuple[str, ...]]], name: str
) -> tuple[str, str, Path, tuple[str, ...]] | None:
    matches = [target for target in targets if name in target[3]]
    return matches[0] if len(matches) == 1 else None


def _log_text(path: Path, lines: int) -> str:
    """The end of a log; `lines == 0` is the whole file."""
    rows = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if lines:
        rows = rows[-lines:]
    return "\n".join(rows)


def _logs(config: Config, server: str, lines: int, every: bool) -> int:
    """List the logs, one log, or all of them.

    No `--follow`: the log a server is writing is the one a failing start names
    in its error, and a terminal that owns the screen is not the place to watch
    it.  Reading a bounded tail is the recurring need.

    **A log that cannot be read is named, never drawn as one that does not
    exist** (SDD Appendix C).  Every branch reads first and tells a missing
    file from a file the process may not open; `Path.exists` cannot make that
    distinction, because it answers False for both.
    """
    targets = _log_targets(config)
    server = server.strip()

    if not server and not every:
        for name, _url, path, _aliases in targets:
            try:
                size = path.stat().st_size
            except FileNotFoundError:
                state = "no log yet"
            except OSError as exc:
                # **A log that cannot be read is not a log that does not
                # exist.**  Answering "no log yet" here would state as fact
                # what the check did not find (SDD Appendix C), so the failure
                # is named in the line instead.
                state = f"the log could not be read: {exc}"
            else:
                state = f"{size} bytes" if size else "no log yet"
            print(f"  {name:<24} {path}  ({state})")
        return 0

    if every:
        for name, _url, path, _aliases in targets:
            print(f"== {name} <{path}> ==")
            try:
                text = _log_text(path, lines)
            except FileNotFoundError:
                print("(no log yet)")
                continue
            except OSError as exc:
                print(f"(the log could not be read: {exc})")
                continue
            if text:
                print(text)
        return 0

    target = _log_target(targets, server)
    if target is None:
        names = ", ".join(sorted({name for name, *_ in targets}))
        print(
            f"slife2: no server called {server!r}; configured logs: {names}",
            file=sys.stderr,
        )
        return 2
    name, _url, path, _aliases = target
    try:
        text = _log_text(path, lines)
    except FileNotFoundError:
        print(f"slife2: {name} has no log at {path}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(
            f"slife2: {name}'s log at {path} could not be read: {exc}",
            file=sys.stderr,
        )
        return 2
    if text:
        print(text)
    return 0


def _probe(
    config: Config,
    prompt: str | None,
    agent: str,
    timeout: float | None,
    channel: str | None,
) -> int:
    """Ask a running agent one task, and print its terminal reply.

    **Three roads, one answer contract.**  `a2a` (the default) is a mock peer:
    a `task_request` on the peer network, answered by the model's own
    `task_response`.  `agent-task` starts a task as the agent: it runs one turn
    of the agent's own and its delivered `agent-task:<name>` message is the
    answer — never the window's assistant text, which answers everything folded
    into the turn.  `tui` types the message into the agent's window through the
    TUI server, and the turn it starts is the answer.
    """
    import asyncio

    from slife2.clients.a2a import ProbeError

    text = (prompt or "").strip()
    if not text:
        print("slife2: probe needs a prompt (`--prompt`)", file=sys.stderr)
        return 2
    try:
        if channel == "agent-task":
            from slife2.clients.agent_task import probe_agent_task

            result = asyncio.run(probe_agent_task(config, agent, text, timeout=timeout))
        elif channel == "tui":
            from slife2.clients.tui import probe_tui

            result = asyncio.run(probe_tui(config, agent, text, timeout=timeout))
        else:
            from slife2.clients.a2a import probe

            # **The probe's loop needs socket callbacks.**  aiomqtt drives
            # paho through `loop.add_reader`/`loop.add_writer`, and Windows'
            # default Proactor loop implements neither: the connection's
            # callbacks raised `NotImplementedError`, the request never left,
            # and the probe timed out behind a wall of tracebacks.  The
            # selector loop is the one that has both — the a2a plugin serves
            # on it for the same reason — and the factory changes this run's
            # loop only, not the process's policy (the TUI channel keeps the
            # platform default).
            factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
            result = asyncio.run(
                probe(config, agent, text, timeout=timeout), loop_factory=factory
            )
    except ProbeError as exc:
        print(f"slife2: probe failed: {exc}", file=sys.stderr)
        return 3
    print(result.text)
    print(f"agent={agent} task={result.task_id}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for the `slife2` console script."""
    # **UTF-8 on both streams, whatever the console codepage is.**  A redirect
    # on Windows uses the locale encoding strictly, and `slife2 logs` reads with
    # `errors="replace"`: one undecodable byte in a log becomes U+FFFD, which is
    # unencodable in cp936 and cp1252, so the command a person redirects to a
    # file died with a `UnicodeEncodeError`.  The daemons already get
    # `PYTHONIOENCODING=utf-8`; this is the same answer for the CLI itself.
    for stream in (sys.stdout, sys.stderr):
        # `getattr` because a test may hand us a stream that is not a
        # `TextIOWrapper`, and `reconfigure` is the text layer's option.
        configure = getattr(stream, "reconfigure", None)
        if configure is not None:
            configure(encoding="utf-8", errors="replace")
    # **Before any loop is made**, because every command may make one and none
    # of them owns the Windows Proactor's close: `probe` and `_open_catalogue`
    # each run their own `asyncio.run`, and the window's loop is Textual's.
    # `slife2.helpers.proactor` states what this fixes.
    from slife2.helpers.proactor import tolerate_reset_on_close

    tolerate_reset_on_close()
    args = _parse_args(argv)
    if args.lang:
        # **Set before anything is built**, because every string the window draws
        # is resolved at the moment it is composed — and before the servers are
        # ensured, so that a window is never opened in one language and finished
        # in another.  The import is here rather than at module scope for this
        # module's usual reason: `slife2.libs.host.config` and the servers stay
        # importable without a UI: the table lives in the libraries now
        # (`slife2.libs.harness.i18n`), which needs nothing but the stdlib.
        from slife2.libs.harness.i18n import set_language

        set_language(args.lang)

    try:
        config_path = find_config_path()
        # **A broker-sourced organization is fetched once here.**  The command
        # is about to decide whether this agent is a post before any plugin is
        # started, and the document that names the posts is on the broker; a
        # later read is the peer plugin's cache, and the loader's own default
        # stays a file read.
        config: Config = load(fetch_shared=True)
        post, post_profile = post_reference(
            args.post or "", config.organization.profiles
        )
        if args.a2a_broker and not config.peer_agent.configured:
            # **The flag cannot make a mesh**, because the section's presence is
            # the switch (`A2ASettings`).  Refused here, against the file this
            # command was told to read, rather than in the loader — a shared
            # daemon loads other homes' files too, where the process-wide env
            # var must not turn into a refusal of a config it does not describe.
            print(
                f"slife2: --a2a-broker {args.a2a_broker} names a broker to use, "
                f"but this machine is not on the peer network: there is no "
                f"`peer_agent:` section in {config_path}",
                file=sys.stderr,
            )
            return 2

        # **A post is the run's choice, and the charter must exist.**  The name
        # this command is about to claim no longer has to be a post — an agent
        # takes one with `--post coder.dev`, and the claim records it for the
        # servers that render the prompt and decide approvals.  A run without
        # `--post` is classic, which is never refused.  Only `run` starts an
        # agent; `probe` asks one that already exists.
        if args.command == _RUN:
            refusal = post_refusal(config, post, post_profile)
            if refusal:
                print(
                    f"slife2: {refusal}\n"
                    f"  The post is defined in `organization.profiles:` (or the "
                    f"domain's document); a run without --post is classic.",
                    file=sys.stderr,
                )
                return 2

        # **`status`, `down` and `logs` run before the model is resolved.**
        # They are what an operator runs to recover from a stale `default:`;
        # resolving it first made those commands exit 2 without running at all.
        if args.command == "status":
            return _status(config, as_json=args.json)
        if args.command == "down":
            return _down(config, force=args.force)
        if args.command == "logs":
            return _logs(config, args.server, args.lines, args.all)
        if args.command == "probe":
            return _probe(config, args.prompt, args.agent, args.timeout, args.channel)

        # The provider itself is not needed here: the TUI talks to the *agent*
        # server, which is the one that knows which model server to use.  What
        # is needed is the reference — because `--model` may be a bare provider
        # name and the wire wants `provider/model` — and the model's own entry,
        # which is where everything the status bar says about the model comes
        # from: its window, whether it reasons, whether it reads images.
        #
        # Resolved here rather than after the servers are up so that a `--model`
        # naming something that does not exist is one line and no processes.
        model_reference, model_settings = tui_model(config, args.model or "")
    except ConfigError as exc:
        # A config mistake is worth a one-line message rather than a traceback:
        # nothing has started yet, and the fix is in the file being named.
        print(f"slife2: {exc}")
        return 2

    # Imported here rather than at module scope so `slife2.libs.host.config` and the
    # servers stay importable without pulling in fastmcp or Textual.
    from slife2.libs.host.launcher import AgentInUse, claim_agent, others_running
    from slife2.tui.app import SlifeApp

    code = 0
    claimed = False
    try:
        # The name is claimed for the lifetime of the TUI, and refused rather
        # than shared if another instance already answers to it: an agent name
        # is an identity, and two live claims on one identity is a contradiction
        # rather than a configuration.  Note what it does not do — the servers
        # stay shared with every other agent.
        with claim_agent(
            args.agent,
            headless=args.headless,
            post=post,
            post_profile=post_profile,
        ):
            claimed = True
            # Before the servers are ensured, so that a daemon starting now —
            # and the walks it does on the way up — already knows about this
            # home rather than learning about it one call later.
            _open_home()
            if offset := config.port_offset:
                # Said out loud because the addresses below are not the ones a
                # reader who knows the config expects: on WSL in mirrored mode
                # every port moves so that the native Windows stack keeps the
                # documented ones.
                print(f"  port offset: {offset}")
            # What the status bar starts on, from the ask that makes the
            # catalogue.  `None` is "no answer yet" and is what the bar draws
            # nothing for; the start-up path below always replaces it with the
            # pair before the window opens, and a turn keeps it current.
            tool_counts = None
            code = _ensure(config, config_path)
            if code == 0:
                # **And the home is made whole before the window opens.**  One
                # call to the hub, and it is the call a turn would have made:
                # `agents/tools.db` is the hub's file, so asking is the only way
                # to make it exist, and a `--data-dir` an agent is started in has
                # its tool set from the first moment rather than from the first
                # message.  See `_open_catalogue`, which answers the pair the
                # bar shows as well as making the file.
                tool_counts = _open_catalogue(config)
                if tool_counts is None:
                    code = 2
            if code == 0:
                app = SlifeApp(
                    tui_url(config, args.url),
                    agent=args.agent,
                    model=model_reference,
                    # What this model is, from its own config entry: the status
                    # bar renders each of these from what it is handed.  The
                    # bar's percentage is against the **prompt budget** — the
                    # window minus the completion request — because the
                    # provider counts both against one window.
                    context_window=model_settings.prompt_window,
                    thinking=model_settings.reasoning,
                    vision=model_settings.accepts_images,
                    # What the model holds against what the catalogue holds,
                    # from the ask that made it — the bar's first pair, replaced
                    # live by each turn's refresh.
                    tool_counts=tool_counts,
                    # Where this window attaches, so another channel can hand it
                    # a message (`slife2.plugins.tui.server`).  One address for every
                    # agent: what picks out this window is the agent name it
                    # attaches under, not a port of its own.
                    control_url=control_url(config),
                    # And where it holds its place on the A2A mesh, if this
                    # machine is on one: an agent's window is what puts it
                    # online, so the address has to reach the window rather
                    # than the plugin that was already started without it.
                    mesh_url=mesh_url(config),
                    # The tasks the picker offers beside the subagents.  A
                    # machine without the plugin gets `""`, and the key then
                    # asks only the agent server.
                    task_url=task_url(config),
                    # Where the status bar reads the tool servers' states: the
                    # hub's own `servers` answer, not a second account kept by
                    # the window.
                    servers_url=servers_url(config),
                    # The window's display mode, from `tui.display:`; `Ctrl+L`
                    # switches it and writes the choice back to this file.
                    display_mode=config.tui.display,
                    config_path=str(config_path),
                    # A headless window has nobody to press an approval row or
                    # fill a surface, so its turns are unattended (§7.7): the
                    # only thing `--headless` passes into the app beyond the
                    # display mode.
                    watched=not args.headless,
                )
                # **The whole of `--headless`, and it is the window either
                # way.**  The same three connections, the same queue, the same
                # turns, the same prompts — a message a channel or a peer hands
                # this agent becomes a turn here exactly as it does on a screen.
                # What the flag decides is the *driver*, which writes nothing
                # and reads nothing, and the `watched` its turns declare, which
                # nothing in this window can answer; what tells a model that
                # nobody is there is the claim it was written into
                # (`claim_agent` above), which the agent server renders into the
                # system prompt.
                # **Mouse reporting is on, but the Windows driver limits it
                # to a held button's motion plus the wheel** (`1002`+`1006`,
                # not the any-motion mode): a terminal left in it after a hard
                # kill reports a click, a wheel or a drag, not every pointer
                # move — and a drag is what selecting text is.
                # PageUp/PageDown page the transcript too.
                try:
                    app.run(headless=args.headless)
                except Exception:
                    _write_tui_crash(args.agent, traceback.format_exc())
                    raise
                finally:
                    # **The shell inherits the console's pending input.**  A
                    # terminal's answer to a Textual query — cursor position,
                    # device attributes, colours — still queued when the window
                    # exits is read by the shell as typed text; that is the
                    # wall of escape sequences on the command line after a
                    # crash.  Drain it while the window is gone and before the
                    # shell gets the console back.  A headless run has no
                    # window and no such queue to drain.
                    if not args.headless:
                        flush_console_input()
    except AgentInUse as exc:
        print(f"slife2: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        # **Ctrl+C, and the one path that reaches here is the headless one.**
        # A window reads Ctrl+C as a key (`SlifeApp.action_interrupt`: cancel
        # the turn, or quit when there is none), so the app returns by itself
        # and this branch is never taken.  With no terminal there is no input
        # reader and the signal reaches Python instead, which cancels the app
        # — Textual runs its shutdown on the way out, and *that* is what closes
        # the two held calls and takes the agent off the mesh.  All that is left
        # here is to not print a traceback for a stop somebody asked for: the
        # `finally` below still takes the stack down like any other exit.
        pass
    finally:
        # The last client out stops the servers, on every exit path — a normal
        # quit, Ctrl+C, or the TUI dying.
        #
        # This is the other half of "the servers are daemons".  They must
        # outlive *a* client, or sharing would be meaningless, but not the last
        # one: otherwise an ordinary exit leaves the servers running until the
        # next reboot.  `others_running` counts by pid liveness, so a client
        # that was killed — and so never deregistered — cannot keep them alive.
        #
        # **The exit is uninterruptible from here.**  The window is already
        # gone; the Ctrl+C a double press sends a moment later is this exit
        # being asked for again, and it must not abort the client check or the
        # stop — see `_uninterruptible`.
        with _uninterruptible():
            if claimed and not args.keep_servers and not others_running():
                print("  last instance out; stopping the shared servers")
                # **`everything` is what "the shared servers" means.**  This is
                # the machine's last client, not this config's: a backend
                # another config started is still a daemon with nobody left to
                # stop it.
                _down(config, everything=True)
    return code
