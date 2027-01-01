"""The facts the installer needs from inside the project.

`seed` puts the shipped configuration, the machine-level `machine.yaml` and the
bundled `skills/` and `jobs/` where slife2 will read them, with **three update
rules**: `slife2.yaml` and its `context.yaml` follow the release — a changed
shipped copy replaces the live one, which is renamed to
`slife2-deprecated.yaml` or `context-deprecated.yaml` — and `machine.yaml`
follows the release the same way, its previous copy kept as
`machine-deprecated.yaml` — while `skills/` and `jobs/` are the system's
delivery and a reinstall replaces them.  The model's guide is not a home file:
it is the `guide.j2` template the agent ships and renders per conversation for
the selected policy.
`require` reads the *shipped* configuration with the project's own loader
and prints every external program it names, with the place that names it — and,
for a `cli:` entry, the line that installs it.  The home's `slife2.yaml` is the
server's file and may lag a release; it is never the installer's source of
requirements.  The installer maps those names to packages and installs them;
nothing here installs anything.  `secrets` reads the *shipped* configuration
for the credentials it references, so the installer can say which
`credstore set` commands would make it work — the same source as `require`, so
a credential the release dropped stops being suggested.

    python install_helper.py seed --source <repo>/slife2.yaml --home <dir> [--dry-run]
    python install_helper.py require --source <repo> --home <dir>
    python install_helper.py secrets --source <repo>

`seed` is stdlib-only and can run on any Python 3.  `require` and `secrets`
import slife2, so they run with the project virtualenv's interpreter after
`uv sync`.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import sys
from pathlib import Path

CONFIG_NAME = "slife2.yaml"
#: The context surfaces and their policies, delivered beside `slife2.yaml`
#: (`slife2.libs.host.context_config`).
CONTEXT_NAME = "context.yaml"
#: The machine-level configuration: one file for every home on the machine.
#: A home's `slife2.yaml` must not carry its sections, so the installer seeds it
#: beside the machine's own root rather than into the (possibly separate) home.
MACHINE_NAME = "machine.yaml"
#: Where the live machine file is kept when the shipped one replaces it.  Like
#: `slife2-deprecated.yaml`, a name slife2 never reads.
MACHINE_DEPRECATED_NAME = "machine-deprecated.yaml"
#: `slife2.libs.host.paths.MACHINE_ENV_VAR`, repeated because `seed` is
#: stdlib-only and runs before the package is importable.
MACHINE_ENV_VAR = "SLIFE2_MACHINE_CONFIG"
#: Where the live configuration is kept when the shipped one replaces it.  A
#: name slife2 never reads: `find_config_path` looks for `slife2.yaml` only.
DEPRECATED_NAME = "slife2-deprecated.yaml"
#: Where the live context policies are kept when the shipped copy replaces them.
CONTEXT_DEPRECATED_NAME = "context-deprecated.yaml"


def _say(message: str) -> None:
    print(message)


def _warn(message: str, label: str = "config") -> None:
    print(f"{label}: {message}", file=sys.stderr)


def _seed_file(
    source: Path,
    home: Path,
    *,
    name: str,
    deprecated_name: str,
    label: str,
    dry_run: bool,
) -> int:
    """Place the shipped *name* in *home*, keeping the replaced file beside it.

    **The shipped file wins.**  A checkout's own file is already the live one,
    so seeding it beside itself is a no-op; any other home gets the shipped
    file under its own name when it has none, and when it has a differing one,
    that file is renamed to *deprecated_name* and the shipped file takes its
    place.  The deprecated name is one slife2 never reads: it keeps the old
    configuration for the person to consult.

    The new file is staged beside the live one first, so a failed write leaves
    the home with a configuration either way: the live file when the rename has
    not happened yet, the deprecated copy once it has.
    """
    if not source.is_file():
        _warn(
            f"no shipped {name} at {source}; the home gets no {name}, and "
            f"slife2 requires one.",
            label,
        )
        return 0

    try:
        source = source.resolve()
        home = home.resolve()
        live = home / name
        deprecated = home / deprecated_name
        if source.parent == home:
            _say(
                f"{label}: checkout detected; {live} is the live file; nothing to seed."
            )
            return 0
        if not live.exists():
            if dry_run:
                _say(f"{label}: would create {live} from the shipped {name}.")
                return 0
            home.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, live)
            _say(f"{label}: created {live} from the shipped {name}.")
            return 0

        shipped = source.read_bytes()
        if live.read_bytes() == shipped:
            _say(f"{label}: {live} already matches the shipped {name}.")
            return 0
        if dry_run:
            _say(
                f"{label}: would rename {live} to {deprecated} and install the "
                f"shipped {name}."
            )
            return 0
        staged = home / f".{name}.new"
        try:
            shutil.copyfile(source, staged)
            live.replace(deprecated)
            staged.replace(live)
        finally:
            if staged.exists():
                staged.unlink()
        _say(
            f"{label}: replaced {live} with the shipped {name}; the previous "
            f"file is at {deprecated}."
        )
        return 0
    except OSError as exc:
        _warn(f"{exc}", label)
        return 1


#: The bundled content directories the installer seeds beside the config.
#: Both are things a person or a model *uses*, not project source: `skills/`
#: ships the playbooks and `jobs/` ships the code-defined tools.
SEED_TREES = ("skills", "jobs")


def seed_trees(source: Path, home: Path, dry_run: bool) -> int:
    """Copy the bundled `skills/` and `jobs/` into *home*, overwriting.

    **Overwrite is the whole update story.**  A reinstall replaces a bundled
    file with the one it ships; a skill or job the user added under a name of
    its own is not in the source and stays.  The v1 installer preserved a
    changed bundled file under a versioned name instead; this is deliberately
    simpler — the bundle is the authority, and editing a seeded file is editing
    a copy.

    **A copy that fails is a warning, not a fatal install.**  The configuration
    is in place and the install continues; a file held open by an editor or
    another slife2 is the common failure on Windows, and the fix is to close it
    and run the installer again.  Aborting the whole install over retryable
    content is exactly how a self-healing problem becomes a dead end.

    A checkout whose home is the checkout itself is a no-op: the source *is*
    the destination, so there is no update to make.  A home pointed elsewhere
    from a checkout is seeded like any other.
    """
    try:
        root = source.resolve()
        target = home.resolve()
        if root == target:
            _say("skills/jobs: checkout detected; nothing to seed.")
            return 0
        for name in SEED_TREES:
            src = root / name
            if not src.is_dir():
                _say(f"{name}: no bundled directory at {src}; nothing to seed.")
                continue
            dst = target / name
            if dry_run:
                _say(f"{name}: would copy {src} -> {dst}, overwriting same names.")
                continue
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copytree(
                src,
                dst,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            _say(f"{name}: seeded {dst}; same names overwritten.")
        return 0
    except OSError as exc:
        print(
            f"skills/jobs: {exc}\n"
            "  the configuration is in place and the install continues; only "
            "the bundled skills/jobs could not be copied. Close whatever holds "
            "the file (an editor, another slife2) and run the installer again "
            "to finish seeding.",
            file=sys.stderr,
        )
        return 0


def machine_config_path() -> Path:
    """Where the machine-level configuration lives, as the package names it."""
    override = os.environ.get(MACHINE_ENV_VAR)
    return Path(override) if override else Path.home() / ".slife2" / MACHINE_NAME


def _seed_machine(source: Path, dry_run: bool) -> int:
    """Place the shipped `machine.yaml`, keeping the previous one beside it.

    **The machine file follows the release like `slife2.yaml`.**  It is the
    machine-level declaration, and the release is its source: a changed live
    file is renamed to `machine-deprecated.yaml` and the shipped one takes its
    place.  The deprecated name is one slife2 never reads, so the operator can
    consult what the previous release said.  The file is seeded beside the
    machine root (`~/.slife2`, or wherever `SLIFE2_MACHINE_CONFIG` points), not
    into the home — one machine has one such file.
    """
    shipped = source.parent / MACHINE_NAME
    if not shipped.is_file():
        _warn(
            f"no shipped {MACHINE_NAME} at {shipped}; the machine config is "
            f"not seeded, so slife2 runs on the built-in endpoints",
            MACHINE_NAME,
        )
        return 0
    live = machine_config_path()
    return _seed_file(
        shipped,
        live.parent,
        name=MACHINE_NAME,
        deprecated_name=MACHINE_DEPRECATED_NAME,
        label=MACHINE_NAME,
        dry_run=dry_run,
    )


def seed(source: Path, home: Path, dry_run: bool) -> int:
    """Place the shipped documents, the machine config, and the bundled trees.

    One step, the same source root, and **three update rules in it**:
    `slife2.yaml` and its `context.yaml` follow the release — the shipped copy
    replaces a differing live one, which is renamed to `slife2-deprecated.yaml`
    or `context-deprecated.yaml` — `machine.yaml` follows the same way, with
    the previous copy kept as `machine-deprecated.yaml`, while `skills/` and
    `jobs/` are the system's delivery and are copied over the home with files
    of the same name replaced.  A checkout whose home is the checkout itself is
    a no-op for the home's files; the machine file is still seeded beside
    `~/.slife2`.
    """
    code = _seed_file(
        source,
        home,
        name=CONFIG_NAME,
        deprecated_name=DEPRECATED_NAME,
        label="config",
        dry_run=dry_run,
    )
    if code:
        return code
    code = _seed_file(
        source.parent / CONTEXT_NAME,
        home,
        name=CONTEXT_NAME,
        deprecated_name=CONTEXT_DEPRECATED_NAME,
        label=CONTEXT_NAME,
        dry_run=dry_run,
    )
    if code:
        return code
    _seed_machine(source, dry_run)
    return seed_trees(source.parent, home, dry_run)


def _first_word(command: str) -> str:
    """The program a configured command line names.

    The same split `slife2.plugins.cli.server._missing_program` makes, because
    both answer the same question: what has to be on PATH for this entry to
    run.  A line that cannot be split names nothing here; the config loader
    refuses those before an entry exists.
    """
    try:
        words = shlex.split(command, posix=False)
    except ValueError:
        return ""
    return words[0].strip("\"'") if words else ""


def _add(
    needed: dict[str, set[str]],
    hints: dict[str, str],
    executable: str,
    origin: str,
    hint: str = "",
) -> None:
    """Record one program, and the config's own answer to "how do I get it".

    The first hint wins: an executable named by two `cli:` entries is one
    program, and one install command is enough to act on.
    """
    executable = executable.strip()
    if not executable:
        return
    needed.setdefault(executable, set()).add(origin)
    if hint:
        # **One line per program.**  A tab or a newline in the operator's
        # sentence would split the line the installers read, so the hint keeps
        # its words and loses its layout.
        hints.setdefault(executable, " ".join(hint.split()))


#: The reference syntax `slife2.libs.host.config` resolves.  Kept here rather
#: than imported: this reads the file before the project decides whether it is
#: valid, and the loader's pattern is private.
_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _record(found: dict[str, list[str]], name: str, origin: str) -> None:
    origins = found.setdefault(name, [])
    if origin not in origins:
        origins.append(origin)


def _references(value: object, path: str, found: dict[str, list[str]]) -> None:
    """Walk one configuration value, recording every credential it names."""
    if isinstance(value, dict):
        for key, item in value.items():
            _references(item, f"{path}.{key}" if path else str(key), found)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _references(item, f"{path}[{index}]", found)
    elif isinstance(value, str):
        for match in _REFERENCE.finditer(value):
            _record(found, match.group(1), path)


def secrets(source: Path) -> int:
    """Print the credentials the shipped configuration references, and where.

    **The shipped configuration, not the home's**, for the reason `require`
    reads it: the hints describe what the release being placed needs, and the
    home's file may still name a credential this release dropped.  It reads both
    shipped files — `slife2.yaml` and `machine.yaml` — because the machine
    template names the tunnel's `${NGROK_AUTHTOKEN}`.

    **A hint, not a check.**  Whether a key is already in the environment or
    in credstore is deliberately not asked: resolving every reference would
    consult the keyring once per key, and the operator can read that off
    `credstore list` — a key already configured is simply a line to ignore.

    One line per credential, in the order the files first name it:
    ``<credential><TAB><origin>, <origin>``.
    """
    from ruamel.yaml import YAML
    from ruamel.yaml.error import YAMLError

    found: dict[str, list[str]] = {}
    for path in (source / CONFIG_NAME, source / MACHINE_NAME):
        if not path.is_file():
            if path.name == CONFIG_NAME:
                _warn(f"no {CONFIG_NAME} at {path}; nothing to suggest.")
                return 0
            continue
        try:
            raw = YAML(typ="safe").load(path) or {}
        except (YAMLError, OSError) as exc:
            _warn(f"cannot read {path}: {exc}")
            return 2
        _references(raw, "", found)
    for name, origins in found.items():
        print(f"{name}\t{', '.join(origins)}")
    return 0


def require(source: Path, home: Path) -> int:
    """Print `<executable><TAB><origin>[<TAB><install>]` for every program.

    **The shipped configuration, not the home's.**  The installer installs what
    the release it is placing needs, so it reads the `slife2.yaml` and
    `machine.yaml` in *source* — the same files `seed` places.  The home's file
    belongs to the server: before
    `seed` runs it may still be the last release's, and the operator may have
    edited it.  Reading it here made an upgrade depend on the home's file being
    current — and, when the new build refused an old key, stopped installing
    anything at all.  The home is still where `skills/` comes from: the bundled
    ones are seeded there, and a person's own skill is installed with them.

    **The third column is the `cli:` entry's `install:` line**, and only when
    every origin naming the program is a `cli:` entry.  Those entries are the
    one family the installer treats as a hint: it prints the line for a program
    it cannot install, the way it prints `credstore set` for a credential.
    A program an MCP server, a REST proxy, a tunnel or a skill names is
    required — a hint beside it would read as permission to leave it missing —
    so the third column is left off as soon as one such origin is present.
    """
    from slife2.libs.host.config import ConfigError, load

    # **The release's machine template, not the operator's machine file.**
    # Requirements are what this release needs; the live machine config may
    # name a provider this build no longer has, or name none at all yet.
    os.environ[MACHINE_ENV_VAR] = str(source / MACHINE_NAME)

    try:
        config = load(source / CONFIG_NAME)
    except ConfigError as exc:
        _warn(str(exc))
        return 2

    needed: dict[str, set[str]] = {}
    hints: dict[str, str] = {}
    _add(needed, hints, "uv", "bootstrap")
    _add(needed, hints, "python", "bootstrap")

    # **A configured mesh means the one broker this build speaks.**  `provider:`
    # is validated at load and only `mosquitto` is accepted, so there is no
    # second value to compare against here.
    if config.peer_agent.configured:
        _add(needed, hints, "mosquitto", "peer_agent")
    if config.subagent.network.configured:
        _add(needed, hints, "mosquitto", "subagent")

    # The provider classes own the default binary names; reading them here is
    # what keeps this helper from spelling `ssh`/`cloudflared` a second time.
    from slife2.plugins.file_tunnel.providers import (
        CloudflareQuickTunnel,
        LocalhostRunTunnel,
    )

    tunnel_binaries = {
        "localhost.run": LocalhostRunTunnel.default_binary,
        "cloudflare": CloudflareQuickTunnel.default_binary,
    }
    for name in config.file_tunnel.providers:
        options = config.file_tunnel.options_for(name)
        binary = str(options.get("binary") or tunnel_binaries.get(name, ""))
        if binary:
            _add(needed, hints, binary, f"file-tunnel.providers.{name}")

    for name, entry in config.mcp.items():
        _add(needed, hints, _first_word(entry.command), f"mcp:{name}")
    for name, entry in config.rest_apis.items():
        _add(needed, hints, _first_word(entry.command), f"rest-api:{name}")
    for name, entry in config.cli.items():
        _add(
            needed,
            hints,
            _first_word(entry.command),
            f"cli:{name}",
            hint=entry.install,
        )

    # The home's skills, not the source's: the seeded bundle is there, and so
    # is any skill the person wrote.
    skills = home / "skills"
    if skills.is_dir():
        from slife2.plugins.skills.playbooks import scan

        for skill in scan(skills):
            for executable in skill.requires.bins:
                _add(
                    needed,
                    hints,
                    executable,
                    f"skill:{skill.name}.requires.bins",
                )

    for executable in sorted(needed):
        origins = needed[executable]
        line = f"{executable}\t{','.join(sorted(origins))}"
        hint = hints.get(executable, "")
        if hint and all(origin.startswith("cli:") for origin in origins):
            line += f"\t{hint}"
        print(line)
    return 0


def main(argv: list[str] | None = None) -> int:
    # **UTF-8 on both streams, whatever the console code page is.**  The
    # installers read one line per requirement, and a `cli:` hint is the
    # operator's own sentence — Chinese here, but any language in principle.
    # Windows would otherwise encode it in cp936 (or whatever the machine uses)
    # while both scripts decode it as UTF-8 (`install.ps1` sets the console
    # encoding for exactly this), splitting characters at the line boundary.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:  # pragma: no cover - a Python older than 3.7
            pass

    parser = argparse.ArgumentParser(prog="install_helper.py")
    commands = parser.add_subparsers(dest="command", required=True)

    seed_parser = commands.add_parser("seed", help="place the shipped configuration")
    seed_parser.add_argument("--source", required=True)
    seed_parser.add_argument("--home", required=True)
    seed_parser.add_argument("--dry-run", action="store_true")

    require_parser = commands.add_parser("require", help="list configured programs")
    require_parser.add_argument("--source", required=True)
    require_parser.add_argument("--home", required=True)

    secrets_parser = commands.add_parser(
        "secrets", help="list the credentials the configuration references"
    )
    secrets_parser.add_argument("--source", required=True)

    args = parser.parse_args(argv)
    if args.command == "seed":
        return seed(Path(args.source), Path(args.home), args.dry_run)
    if args.command == "require":
        return require(Path(args.source), Path(args.home))
    return secrets(Path(args.source))


if __name__ == "__main__":
    raise SystemExit(main())
