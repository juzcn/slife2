"""The installer scripts, without running an install.

These are static and helper-level checks: the shell parses, the PowerShell
parses, the requirement helper covers everything the effective configuration
names, and the config seeder replaces a changed live file while keeping it as
`slife2-deprecated.yaml`.  Nothing here installs a package, elevates, or
touches a real home.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
HELPER = SCRIPTS / "install_helper.py"
SHELL = SCRIPTS / "install.sh"
POWERSHELL = SCRIPTS / "install.ps1"
BATCH = SCRIPTS / "install.cmd"

pytestmark = pytest.mark.unit

#: The sections every file must have (SDD §4.1).  `require` loads the home's
#: file, so a config these tests hand it has to be one the loader accepts.
REQUIRED = """\
providers:
  local:
    api: openai-completions
    base_url: https://example.test/v1
    models: [{model: big, context_window: 1000}]
embeddings:
  providers:
    local:
      base_url: http://127.0.0.1:17347/v1
      model: big-emb
"""


def _commands(text: str) -> list[str]:
    """The script's lines that can run something, as opposed to prose."""
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def _bash() -> str | None:
    """The shell, avoiding Git for Windows' login wrapper.

    Git ships two `bash.exe`s: `bin\\bash.exe` starts a login shell, and its
    `/etc/profile` puts Git's own directories — where `curl.exe` lives — ahead
    of the PATH a test passed, so a stub `curl` could never be found.  The
    shell itself is `usr\\bin\\bash.exe` and leaves PATH alone.  Everywhere else
    `which` already names the shell.
    """
    bash = shutil.which("bash")
    if bash is None:
        return None
    wrapper = Path(bash)
    if sys.platform == "win32" and wrapper.parent.name.lower() == "bin":
        real = wrapper.parent.parent / "usr" / "bin" / wrapper.name
        if real.is_file():
            return str(real)
    return bash


def test_installer_files_exist() -> None:
    for path in (SHELL, POWERSHELL, BATCH, HELPER):
        assert path.is_file(), path
        assert path.stat().st_size > 0, path


def test_shell_syntax() -> None:
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not available")
    # **The script goes in on stdin, as bytes.**  On Windows `bash` may be
    # WSL's alias (`System32\bash.exe`), whose arguments are translated to Linux
    # paths — a Windows path this test passed as an operand arrived as
    # `D:DevWorkspaceslife2scriptsinstall.sh`.  Bytes rather than text because
    # subprocess's text mode translates `\n` to `\r\n` on the way in, and a
    # shell script with CRLF endings is a syntax error in bash.
    result = subprocess.run(
        [bash, "-n"],
        input=SHELL.read_text(encoding="utf-8").encode("utf-8"),
        capture_output=True,
        cwd=ROOT,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", "replace")


def test_powershell_syntax() -> None:
    powershell = shutil.which("powershell") or shutil.which("pwsh")
    if powershell is None:
        pytest.skip("PowerShell is not available")
    script = (
        "$e=$null; [void][System.Management.Automation.Language.Parser]::ParseFile("
        f"'{POWERSHELL}', [ref]$null, [ref]$e); "
        "if ($e) { $e | ForEach-Object { $_.Message }; exit 1 }"
    )
    result = subprocess.run(
        [powershell, "-NoProfile", "-Command", script],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="the shell installer is POSIX-only")
def test_uninstall_keeps_a_failed_entry_and_drains_the_rest(tmp_path: Path) -> None:
    """One failure must not write every later success back as still installed.

    The accumulator was shared across the loop, so after `uv tool uninstall`
    failed, the local node removal that followed succeeded but was re-appended
    to the state file — and the file could never drain.
    """
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not available")
    state = tmp_path / "state.tsv"
    state.write_text("uv-tool\tslife2\tslife2\nlocal\tnode\tnode\n", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(bin_dir / "uv", "#!/bin/sh\nexit 1\n")
    home = tmp_path / "home"
    home.mkdir()

    result = subprocess.run(
        [bash, str(SHELL), "uninstall"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={
            **os.environ,
            "HOME": str(home),
            "SLIFE2_DATA_DIR": str(tmp_path / "data"),
            "SLIFE2_INSTALL_STATE": str(state),
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        },
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert state.read_text(encoding="utf-8").splitlines() == ["uv-tool\tslife2\tslife2"]


@pytest.mark.skipif(sys.platform == "win32", reason="the shell installer is POSIX-only")
def test_uninstall_keeps_a_local_component_that_could_not_be_removed(
    tmp_path: Path,
) -> None:
    """A `local` removal's failure counts, like a package manager's.

    `remove_local` ran several `rm`s and answered with the last one's status,
    so a failed removal in the middle was invisible: the entry drained from the
    state file while the component was still there, and no later run could find
    it again.
    """
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not available")
    state = tmp_path / "state.tsv"
    state.write_text("local\tnode\tnode\n", encoding="utf-8")
    home = tmp_path / "home"
    # `rm -f` refuses a directory without `-r`, which is the failure the
    # per-entry accumulator has to see.
    (home / ".local" / "bin" / "node").mkdir(parents=True)

    result = subprocess.run(
        [bash, str(SHELL), "uninstall"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env={
            **os.environ,
            "HOME": str(home),
            "SLIFE2_DATA_DIR": str(tmp_path / "data"),
            "SLIFE2_INSTALL_STATE": str(state),
        },
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert state.read_text(encoding="utf-8").splitlines() == ["local\tnode\tnode"]


def test_no_elevation_or_system_package_manager() -> None:
    """The installers remain user-level: no root, no system package manager."""
    forbidden = (
        "sudo",
        "winget",
        "runas",
        "add-windowscapability",
        "remove-windowscapability",
    )
    for path in (SHELL, POWERSHELL):
        text = path.read_text(encoding="utf-8").lower()
        for phrase in forbidden:
            assert phrase not in text, f"{path.name}: {phrase}"


def test_no_global_upgrade_or_cleanup() -> None:
    """The scripts may only touch the packages they name."""
    forbidden = (
        "brew upgrade --all",
        "brew cleanup",
        "brew autoremove",
        "apt-get upgrade",
        "apt-get dist-upgrade",
        "apt-get autoremove",
        "dnf upgrade",
        "dnf autoremove",
        "pacman -Syu",
        "pacman -Sy",
        "pacman -Su",
        "pacman -Rns",
        "pacman -Sc",
        "uv cache clean",
        "uv pip uninstall",
        "uv tool upgrade --all",
        "uv venv --clear",
    )
    for path in (SHELL, POWERSHELL):
        commands = "\n".join(_commands(path.read_text(encoding="utf-8")))
        for phrase in forbidden:
            assert phrase not in commands, f"{path.name}: {phrase}"


def test_python_sync_keeps_user_packages() -> None:
    shell = SHELL.read_text(encoding="utf-8")
    powershell = POWERSHELL.read_text(encoding="utf-8")
    assert "uv sync --upgrade --inexact" in shell
    assert "uv sync --upgrade --inexact" in powershell
    assert "uv venv --clear" not in shell
    assert "uv venv --clear" not in powershell


def _write_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def _shell_functions(text: str, *names: str) -> str:
    """The named function definitions, in the order given.

    A function that runs another one needs that helper in the same file; the
    harnesses below source only what they extract.
    """
    functions = []
    for name in names:
        match = re.search(rf"^{name}\(\) \{{.*?^\}}", text, re.MULTILINE | re.DOTALL)
        assert match, f"{name} is missing from install.sh"
        functions.append(match.group(0))
    return "\n".join(functions) + "\n"


def test_mosquitto_install_downloads_the_libraries_it_links(tmp_path: Path) -> None:
    """The dependency closure is downloaded one package at a time.

    A virtual dependency names no candidate — `debconf-2.0` is provided by
    `debconf` — and `apt-get download` answers one such name by downloading
    nothing at all.  The first user-level install therefore extracted mosquitto
    without `libwrap.so.0` and the broker died with exit 127.  The stubs below
    reproduce that apt behaviour, and the stale symlink an older install left in
    `~/.local/bin` (writing the wrapper through it would replace the binary
    with the wrapper, which execs itself).
    """
    if sys.platform != "linux":
        pytest.skip("the apt-based installer is Linux-only")
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not available")

    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    _write_executable(
        stub_bin / "apt-cache",
        """\
#!/bin/sh
if [ "$1" = depends ]; then
    cat <<'EOF'
mosquitto
  Depends: libc6
  Depends: <libc-dev>
  Depends: debconf-2.0
  Depends: libwrap0
EOF
elif [ "$1" = madison ]; then
    case "$2" in
        libc6|libwrap0) printf '%s | 1.0 | test\\n' "$2" ;;
    esac
fi
exit 0
""",
    )
    _write_executable(
        stub_bin / "dpkg",
        """\
#!/bin/sh
case "$1" in
    -s) [ "$2" = libc6 ] && exit 0; exit 1 ;;
    -x)
        name=$(basename "$2" .deb)
        dest=$3
        mkdir -p "$dest/usr/lib/x86_64-linux-gnu" "$dest/usr/sbin"
        : > "$dest/usr/lib/x86_64-linux-gnu/$name.so.0"
        if [ "$name" = mosquitto ]; then
            printf '#!/bin/sh\\necho "mosquitto version 9.9.9"\\n' \
                > "$dest/usr/sbin/mosquitto"
            chmod +x "$dest/usr/sbin/mosquitto"
        fi
        exit 0 ;;
esac
exit 1
""",
    )
    _write_executable(
        stub_bin / "apt-get",
        """\
#!/bin/sh
printf '%s\\n' "$*" >> "$APT_LOG"
packages=""
for arg in "$@"; do
    case "$arg" in
        # The real apt refuses the whole invocation when one name has no
        # candidate, and downloads none of the others.
        debconf-2.0|libc-dev) exit 100 ;;
        -q|download) ;;
        *) packages="$packages $arg" ;;
    esac
done
for pkg in $packages; do
    : > "$pkg.deb"
done
exit 0
""",
    )

    match = re.search(
        r"^install_mosquitto\(\) \{.*?^\}$",
        SHELL.read_text(encoding="utf-8"),
        re.MULTILINE | re.DOTALL,
    )
    assert match, "install_mosquitto is missing from install.sh"
    function_file = tmp_path / "function.sh"
    function_file.write_text(match.group(0) + "\n", encoding="utf-8")

    home = tmp_path / "home"
    harness = tmp_path / "harness.sh"
    harness.write_text(
        """\
set -u
say() { printf '%s\\n' "$*"; }
refresh_path() {
    case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) PATH="$HOME/.local/bin:$PATH" ;; esac
    export PATH
}
. "$FUNCTION_FILE"
export HOME="$TEST_HOME"
export PATH="$STUB_BIN:$PATH"
export APT_LOG="$TEST_HOME/apt.log"
mkdir -p "$HOME/.local/bin" "$HOME/.local/usr/sbin"
printf '#!/bin/sh\\necho "mosquitto version 9.9.9"\\n' > "$HOME/.local/usr/sbin/mosquitto"
chmod +x "$HOME/.local/usr/sbin/mosquitto"
ln -s "$HOME/.local/usr/sbin/mosquitto" "$HOME/.local/bin/mosquitto"
install_mosquitto
""",
        encoding="utf-8",
    )
    result = subprocess.run(
        [bash, str(harness)],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "FUNCTION_FILE": str(function_file),
            "TEST_HOME": str(home),
            "STUB_BIN": str(stub_bin),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr

    log = (home / "apt.log").read_text(encoding="utf-8")
    assert "download mosquitto" in log
    assert "download libwrap0" in log
    assert "debconf-2.0" not in log
    assert "libc-dev" not in log
    assert (home / ".local/usr/lib/x86_64-linux-gnu/libwrap0.so.0").is_file()

    wrapper = home / ".local/bin/mosquitto"
    assert not wrapper.is_symlink()
    assert "LD_LIBRARY_PATH" in wrapper.read_text(encoding="utf-8")
    # The extraction target is still the binary, not the wrapper written over it.
    assert "mosquitto version 9.9.9" in (home / ".local/usr/sbin/mosquitto").read_text(
        encoding="utf-8"
    )


def test_cloudflared_upgrade_replaces_a_running_binary(tmp_path: Path) -> None:
    """A running `cloudflared` may not be written over, only replaced by name.

    The file-tunnel plugin keeps one running, and an install runs beside it.
    `curl -o` on that path fails with ETXTBSY ("Text file busy"); downloading
    to a temporary file and renaming it into place leaves the running inode
    alone.  The fake curl writes to the `-o` target, so the old shape fails the
    way the real one did.
    """
    if sys.platform != "linux":
        pytest.skip("ETXTBSY is the Linux behaviour this pins")
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not available")

    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    _write_executable(
        stub_bin / "curl",
        """\
#!/bin/sh
out=""
while [ $# -gt 0 ]; do
    case "$1" in
        -o) out=$2; shift 2 ;;
        *) shift ;;
    esac
done
printf '#!/bin/sh\\necho new-cloudflared\\n' > "$out"
""",
    )

    home = tmp_path / "home"
    binaries = home / ".local" / "bin"
    binaries.mkdir(parents=True)
    running = binaries / "cloudflared"
    shutil.copyfile("/bin/sleep", running)
    running.chmod(0o755)
    process = subprocess.Popen([str(running), "30"])

    try:
        function_file = tmp_path / "function.sh"
        function_file.write_text(
            _shell_functions(
                SHELL.read_text(encoding="utf-8"),
                "curl_retry",
                "fetch",
                "install_cloudflared",
            ),
            encoding="utf-8",
        )

        harness = tmp_path / "harness.sh"
        harness.write_text(
            """\
set -u
say() { :; }
refresh_path() { :; }
. "$FUNCTION_FILE"
install_cloudflared
""",
            encoding="utf-8",
        )
        result = subprocess.run(
            [bash, str(harness)],
            capture_output=True,
            text=True,
            env={
                **os.environ,
                "HOME": str(home),
                "PATH": f"{stub_bin}:{os.environ['PATH']}",
                "FUNCTION_FILE": str(function_file),
            },
        )
    finally:
        process.kill()
        process.wait()

    assert result.returncode == 0, result.stdout + result.stderr
    assert "new-cloudflared" in running.read_text(encoding="utf-8")
    assert running.stat().st_mode & 0o111, "the replacement is executable"
    assert not list(binaries.glob(".cloudflared.*")), "no temporary file is left"


def test_cloudflared_upgrade_is_skipped_when_the_version_matches(
    tmp_path: Path,
) -> None:
    """`ensure_tool` asks before downloading forty megabytes again.

    The release's "latest" URL redirects to a tag; reading that redirect is one
    small request where the binary is tens of megabytes, and an install that
    changed nothing should not re-download it.
    """
    if sys.platform != "linux":
        pytest.skip("the installer's cloudflared path is POSIX-only")
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not available")

    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    _write_executable(
        stub_bin / "curl",
        """\
#!/bin/sh
printf 'https://github.com/cloudflare/cloudflared/releases/tag/%s\\n' "$LATEST"
""",
    )
    home = tmp_path / "home"
    binaries = home / ".local" / "bin"
    binaries.mkdir(parents=True)
    _write_executable(
        binaries / "cloudflared",
        """\
#!/bin/sh
echo "cloudflared version $INSTALLED (built now)"
""",
    )

    function_file = tmp_path / "function.sh"
    function_file.write_text(
        _shell_functions(
            SHELL.read_text(encoding="utf-8"), "curl_retry", "cloudflared_current"
        ),
        encoding="utf-8",
    )

    def current(installed: str) -> int:
        return subprocess.run(
            [bash, "-c", '. "$FUNCTION_FILE"; cloudflared_current'],
            capture_output=True,
            text=True,
            env={
                **os.environ,
                "HOME": str(home),
                "PATH": f"{stub_bin}:{os.environ['PATH']}",
                "FUNCTION_FILE": str(function_file),
                "LATEST": "2026.10.1",
                "INSTALLED": installed,
            },
        ).returncode

    assert current("2026.10.1") == 0
    assert current("2026.9.0") == 1


def _node_archive(tmp_path: Path) -> tuple[Path, Path]:
    """A Node 24 archive and its SHASUMS, for a stubbed download.

    The inner directory name is irrelevant — `install_node` extracts with
    `--strip-components=1` — and one archive serves every platform line, so the
    test runs on whichever POSIX host CI provides.
    """
    tgz = tmp_path / "node.tgz"
    body = b'#!/bin/sh\necho "v24.99.0"\n'
    with tarfile.open(tgz, "w:gz") as tar:
        for name in ("node", "npm", "npx"):
            info = tarfile.TarInfo(f"node-v24.99.0/bin/{name}")
            info.size = len(body)
            info.mode = 0o755
            tar.addfile(info, io.BytesIO(body))
    sha = hashlib.sha256(tgz.read_bytes()).hexdigest()
    sums = tmp_path / "SHASUMS256.txt"
    sums.write_text(
        "\n".join(
            f"{sha}  node-v24.99.0-{os_name}-{arch}.tar.gz"
            for os_name, arch in (
                ("linux", "x64"),
                ("linux", "arm64"),
                ("darwin", "x64"),
                ("darwin", "arm64"),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    return tgz, sums


def test_an_old_node_is_replaced_not_a_failed_install(tmp_path: Path) -> None:
    """**Node 24 is the requirement; an older copy is the missing case.**

    The first WSL install had Node 22 on PATH and ended with "install Node 24
    or newer" although the installer already knew how to place its own Node 24
    under ~/.local — the same remedy as a missing Node, because ~/.local/bin
    leads the PATH and shadows the system copy.
    """
    if sys.platform == "win32":
        pytest.skip("the shell installer is POSIX-only")
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not available")

    tgz, sums = _node_archive(tmp_path)
    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    _write_executable(stub_bin / "node", '#!/bin/sh\necho "v22.1.0"\n')
    _write_executable(stub_bin / "npx", "#!/bin/sh\nexit 0\n")
    _write_executable(
        stub_bin / "curl",
        """\
#!/bin/sh
out=""
while [ $# -gt 0 ]; do
    case "$1" in
        -o) out=$2; shift 2 ;;
        *) shift ;;
    esac
done
if [ -n "$out" ]; then cp "$NODE_TGZ" "$out"; else cat "$SHASUMS_FILE"; fi
""",
    )

    home = tmp_path / "home"
    home.mkdir()
    function_file = tmp_path / "function.sh"
    function_file.write_text(
        _shell_functions(
            SHELL.read_text(encoding="utf-8"),
            "curl_retry",
            "fetch",
            "hash_file",
            "install_node",
            "ensure_tool",
        ),
        encoding="utf-8",
    )
    harness = tmp_path / "harness.sh"
    harness.write_text(
        """\
set -u
say() { printf '%s\\n' "$*"; }
fail() { printf 'error: %s\\n' "$*" >&2; FAILED=1; }
refresh_path() {
    case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) PATH="$HOME/.local/bin:$PATH" ;; esac
    export PATH
}
record_owned() { printf '%s\\t%s\\t%s\\n' "$1" "$2" "$3" >> "$OWNED_LOG"; }
. "$FUNCTION_FILE"
ensure_tool node "mcp:test"
printf 'NOW=%s\\n' "$(node --version 2>/dev/null)"
printf 'FAILED=%s\\n' "${FAILED:-0}"
""",
        encoding="utf-8",
    )
    owned = tmp_path / "owned.tsv"

    result = subprocess.run(
        [bash, str(harness)],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "HOME": str(home),
            "PATH": f"{stub_bin}:{os.environ.get('PATH', '')}",
            "FUNCTION_FILE": str(function_file),
            "NODE_TGZ": str(tgz),
            "SHASUMS_FILE": str(sums),
            "OWNED_LOG": str(owned),
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "FAILED=0" in result.stdout, result.stdout + result.stderr
    assert "installed node v24.99.0" in result.stdout, result.stdout
    assert "NOW=v24.99.0" in result.stdout, result.stdout
    assert (home / ".local" / "bin" / "node").is_symlink()
    assert "node" in owned.read_text(encoding="utf-8")


def test_a_current_node_is_left_alone(tmp_path: Path) -> None:
    """A Node that answers the requirement starts no download on a re-run."""
    if sys.platform == "win32":
        pytest.skip("the shell installer is POSIX-only")
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not available")

    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    _write_executable(stub_bin / "node", '#!/bin/sh\necho "v24.1.0"\n')
    _write_executable(stub_bin / "npx", "#!/bin/sh\nexit 0\n")
    # Any download attempt is a failure: a current Node must start none.
    _write_executable(stub_bin / "curl", "#!/bin/sh\nexit 1\n")

    home = tmp_path / "home"
    home.mkdir()
    function_file = tmp_path / "function.sh"
    function_file.write_text(
        _shell_functions(SHELL.read_text(encoding="utf-8"), "ensure_tool"),
        encoding="utf-8",
    )
    harness = tmp_path / "harness.sh"
    harness.write_text(
        """\
set -u
say() { printf '%s\\n' "$*"; }
fail() { printf 'error: %s\\n' "$*" >&2; FAILED=1; }
refresh_path() { :; }
record_owned() { :; }
. "$FUNCTION_FILE"
ensure_tool node "mcp:test"
printf 'FAILED=%s\\n' "${FAILED:-0}"
""",
        encoding="utf-8",
    )

    result = subprocess.run(
        [bash, str(harness)],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "HOME": str(home),
            "PATH": f"{stub_bin}:{os.environ.get('PATH', '')}",
            "FUNCTION_FILE": str(function_file),
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "FAILED=0" in result.stdout, result.stdout + result.stderr
    assert "installed node" not in result.stdout, result.stdout


def test_cua_driver_installs_through_the_vendor_installer(tmp_path: Path) -> None:
    """cua-driver is an exe: the shell branch fetches the vendor installer and
    runs it non-interactively, then records what it installed."""
    if sys.platform == "win32":
        pytest.skip("the shell installer is POSIX-only")
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not available")

    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    _write_executable(
        stub_bin / "curl",
        """\
#!/bin/sh
out=""
while [ $# -gt 0 ]; do
    case "$1" in
        -o) out=$2; shift 2 ;;
        *) shift ;;
    esac
done
if [ -n "$out" ]; then
    cat > "$out" <<'SCRIPT'
#!/bin/sh
echo "$@" > "$HOME/vendor-args.txt"
mkdir -p "$HOME/.local/bin"
echo '#!/bin/sh' > "$HOME/.local/bin/cua-driver"
echo 'exit 0' >> "$HOME/.local/bin/cua-driver"
chmod +x "$HOME/.local/bin/cua-driver"
SCRIPT
fi
""",
    )

    home = tmp_path / "home"
    home.mkdir()
    function_file = tmp_path / "function.sh"
    function_file.write_text(
        _shell_functions(
            SHELL.read_text(encoding="utf-8"),
            "curl_retry",
            "fetch",
            "install_cua_driver",
            "ensure_tool",
        ),
        encoding="utf-8",
    )
    harness = tmp_path / "harness.sh"
    harness.write_text(
        """\
set -u
say() { printf '%s\\n' "$*"; }
fail() { printf 'error: %s\\n' "$*" >&2; FAILED=1; }
stage() { shift; "$@" >/dev/null 2>&1; }
refresh_path() { :; }
record_owned() { printf '%s\\t%s\\t%s\\n' "$1" "$2" "$3" >> "$OWNED_LOG"; }
. "$FUNCTION_FILE"
ensure_tool cua-driver "mcp:cua-driver"
printf 'FAILED=%s\\n' "${FAILED:-0}"
""",
        encoding="utf-8",
    )
    owned = tmp_path / "owned.tsv"

    result = subprocess.run(
        [bash, str(harness)],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "HOME": str(home),
            "PATH": f"{stub_bin}:{os.environ.get('PATH', '')}",
            "FUNCTION_FILE": str(function_file),
            "OWNED_LOG": str(owned),
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "FAILED=0" in result.stdout, result.stdout + result.stderr
    assert "installed cua-driver" in result.stdout, result.stdout
    assert (home / ".local" / "bin" / "cua-driver").exists()
    assert (home / "vendor-args.txt").read_text(encoding="utf-8").split() == [
        "--no-connect",
        "--no-test",
        "--no-modify-path",
    ]
    assert owned.read_text(encoding="utf-8").split("\t")[2].strip() == "cua-driver"


def test_the_powershell_installer_replaces_an_old_node(tmp_path: Path) -> None:
    """The Windows half of the same rule: too old falls through to the install.

    `Test-NodeVersion` is a predicate now — it no longer fails the run itself —
    so an old Node reaches `Install-Node` exactly as a missing one does, while a
    current Node with no managed copy is left alone.
    """
    if sys.platform != "win32":
        pytest.skip("the installer's PowerShell host is Windows")
    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("Windows PowerShell is not available")

    old_bin = tmp_path / "old-bin"
    old_bin.mkdir()
    (old_bin / "node.cmd").write_text("@echo off\r\necho v22.1.0\r\n", encoding="utf-8")
    (old_bin / "npx.cmd").write_text("@echo off\r\nexit /b 0\r\n", encoding="utf-8")
    new_bin = tmp_path / "new-bin"
    new_bin.mkdir()
    (new_bin / "node.cmd").write_text("@echo off\r\necho v24.1.0\r\n", encoding="utf-8")
    (new_bin / "npx.cmd").write_text("@echo off\r\nexit /b 0\r\n", encoding="utf-8")

    text = POWERSHELL.read_text(encoding="utf-8")
    function_file = tmp_path / "function.ps1"
    function_file.write_text(
        _powershell_function(text, "Test-NodeVersion")
        + "\n"
        + _powershell_function(text, "Ensure-Node")
        + "\n",
        encoding="utf-8",
    )
    local = tmp_path / "LocalAppData"
    harness = tmp_path / "harness.ps1"
    harness.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "function Say([string]$Message) { Write-Output $Message }\n"
        "function Fail([string]$Message) { throw $Message }\n"
        "function Add-Owned([string]$Manager, [string]$Package, [string]$Tool) { }\n"
        "function Get-NodeLts { [pscustomobject]@{ Version = '24.99.0'; "
        "File = 'node-v24.99.0-win-x64.zip'; Sha = 'stub' } }\n"
        "function Install-Node { $script:Installed = $true; return $true }\n"
        f". '{function_file}'\n"
        f"$env:LOCALAPPDATA = '{local}'\n"
        f"$env:PATH = '{old_bin};' + $env:PATH\n"
        'Write-Output ("OLD=" + (Test-NodeVersion))\n'
        "Ensure-Node\n"
        'Write-Output ("INSTALLED_OLD=" + [bool]$script:Installed)\n'
        "$script:Installed = $false\n"
        f"$env:PATH = '{new_bin};' + $env:PATH\n"
        'Write-Output ("NEW=" + (Test-NodeVersion))\n'
        "Ensure-Node\n"
        'Write-Output ("INSTALLED_NEW=" + [bool]$script:Installed)\n',
        encoding="utf-8",
    )

    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "OLD=False" in result.stdout, result.stdout + result.stderr
    assert "INSTALLED_OLD=True" in result.stdout, result.stdout + result.stderr
    assert "installed node 24.99.0" in result.stdout, result.stdout + result.stderr
    assert "NEW=True" in result.stdout, result.stdout + result.stderr
    assert "INSTALLED_NEW=False" in result.stdout, result.stdout + result.stderr


def test_the_powershell_installer_installs_cua_driver(
    tmp_path: Path,
) -> None:
    """The Windows branch: the vendor installer is fetched and run with the
    flags that keep it to this installer's contract, and a copy already on
    PATH starts nothing."""
    if sys.platform != "win32":
        pytest.skip("the installer's PowerShell host is Windows")
    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("Windows PowerShell is not available")

    text = POWERSHELL.read_text(encoding="utf-8")
    function_file = tmp_path / "function.ps1"
    function_file.write_text(
        _powershell_function(text, "Ensure-CuaDriver") + "\n", encoding="utf-8"
    )
    log = tmp_path / "calls.txt"
    harness = tmp_path / "harness.ps1"
    harness.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "function Say([string]$Message) { Write-Output $Message }\n"
        "function Fail([string]$Message) { throw $Message }\n"
        "function Get-RemoteFile([string]$Url, [string]$Path) { "
        "Add-Content $env:CUA_TEST_LOG ('GET ' + $Url); return $true }\n"
        "function Invoke-Quiet([scriptblock]$Body, [string]$Message) { "
        "Add-Content $env:CUA_TEST_LOG ('RUN ' + $Message); "
        "$script:CuaOnPath = $true; return $true }\n"
        "function Update-ProcessPath { }\n"
        "function Add-Owned([string]$Manager, [string]$Package, [string]$Tool) { "
        "Add-Content $env:CUA_TEST_LOG ('OWNED ' + $Manager + ' ' + $Package + ' ' + $Tool) }\n"
        "function Get-Command { [CmdletBinding()] "
        "param([Parameter(Position=0)][string]$Name) "
        "if ($script:CuaOnPath) { return [pscustomobject]@{ Name = $Name } } "
        "return $null }\n"
        f". '{function_file}'\n"
        "$script:CuaOnPath = $false\n"
        "Ensure-CuaDriver\n"
        "Write-Output 'SECOND'\n"
        "Ensure-CuaDriver\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        capture_output=True,
        text=True,
        env={**os.environ, "CUA_TEST_LOG": str(log)},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "installed cua-driver" in result.stdout, result.stdout + result.stderr
    calls = log.read_text(encoding="utf-8").splitlines()
    assert calls == [
        "GET https://cua.ai/driver/install.ps1",
        "RUN installing cua-driver",
        "OWNED local cua-driver cua-driver",
    ], calls
    assert result.stdout.count("installed cua-driver") == 1, result.stdout


def test_fetch_turns_a_stalled_connection_into_a_retry(tmp_path: Path) -> None:
    """**A silent connection must become a timeout, not a wait.**

    curl has no default timeout for a transfer that stops moving: it waits on
    the kernel's retransmits — minutes — and `--retry` never sees an error to
    retry.  The speed limit turns the silence into exit 28, which the retry
    handles; both live in the wrapper so every download gets them.  This is
    the shape of the first WSL install, where the uv tarball arrived 3.8 KB
    and then stopped while the stage printed dots for five minutes.
    """
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not available")
    if sys.platform == "win32" and "system32" in Path(bash).as_posix().lower():
        pytest.skip("WSL's bash cannot read the Windows paths this harness passes")
    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    log = tmp_path / "curl.log"
    _write_executable(
        stub_bin / "curl",
        """\
#!/bin/sh
printf '%s\\n' "$*" >> "$CURL_LOG"
out=""
while [ $# -gt 0 ]; do
    case "$1" in
        -o) out=$2; shift 2 ;;
        *) shift ;;
    esac
done
printf 'downloaded\\n' > "$out"
""",
    )
    function_file = tmp_path / "function.sh"
    function_file.write_text(
        _shell_functions(SHELL.read_text(encoding="utf-8"), "curl_retry", "fetch"),
        encoding="utf-8",
    )
    out = tmp_path / "out.bin"

    result = subprocess.run(
        [
            bash,
            "-c",
            '. "$FUNCTION_FILE"; fetch "$OUT" "https://example.test/x" --progress-bar',
        ],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "FUNCTION_FILE": str(function_file),
            "CURL_LOG": str(log),
            "OUT": str(out),
            "PATH": f"{stub_bin}:{os.environ['PATH']}",
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert out.read_text(encoding="utf-8") == "downloaded\n"
    called = log.read_text(encoding="utf-8")
    for option in (
        "--retry 5",
        "--connect-timeout 15",
        "--speed-limit 10240",
        "--speed-time 30",
    ):
        assert option in called, called
    assert "https://example.test/x" in called


def test_ensure_uv_wraps_the_official_installers_curl(tmp_path: Path) -> None:
    """**The third-party installer's curl is the one that stalled.**

    `ensure_uv` delegates to astral's script, whose download has no retry and
    no stall detection.  A wrapper first on that command's PATH supplies the
    options without copying the installer's version and platform logic; the
    installer's inner `sh` resolves `curl` again, so it sees the wrapper too.
    """
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not available")
    if sys.platform == "win32" and "system32" in Path(bash).as_posix().lower():
        pytest.skip("WSL's bash cannot read the Windows paths this harness passes")
    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    log = tmp_path / "curl.log"
    _write_executable(
        stub_bin / "curl",
        """\
#!/bin/sh
printf '%s\\n' "$*" >> "$CURL_LOG"
cat <<'EOF'
mkdir -p "$HOME/.local/bin"
printf '#!/bin/sh\\nexit 0\\n' > "$HOME/.local/bin/uv"
chmod +x "$HOME/.local/bin/uv"
EOF
""",
    )
    text = SHELL.read_text(encoding="utf-8")
    match = re.search(r"^ensure_uv\(\) \{.*?^\}", text, re.MULTILINE | re.DOTALL)
    assert match, "ensure_uv is missing from install.sh"
    function_file = tmp_path / "function.sh"
    function_file.write_text(match.group(0) + "\n", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    harness = tmp_path / "harness.sh"
    harness.write_text(
        """\
set -u
say() { :; }
refresh_path() {
    case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) PATH="$HOME/.local/bin:$PATH" ;; esac
    export PATH
}
record_owned() { :; }
die() { printf 'error: %s\\n' "$*" >&2; exit 2; }
stage() { local message=$1; shift; "$@"; }
. "$FUNCTION_FILE"
ensure_uv
""",
        encoding="utf-8",
    )

    result = subprocess.run(
        [bash, str(harness)],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "HOME": str(home),
            "PATH": f"{stub_bin}:/usr/bin:/bin",
            "FUNCTION_FILE": str(function_file),
            "CURL_LOG": str(log),
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert (home / ".local" / "bin" / "uv").is_file()
    called = log.read_text(encoding="utf-8")
    for option in (
        "--retry 5",
        "--connect-timeout 15",
        "--speed-limit 10240",
        "--speed-time 30",
    ):
        assert option in called, called


def test_ensure_uv_leaves_an_installed_uv_alone(tmp_path: Path) -> None:
    """**The automatic update was a silent, unbounded network step.**

    `uv self update` runs astral's installer, which downloads the release
    tarball without a connect timeout: where that host stalls, the first
    numbered step of the install sits quiet for minutes before anything is
    attempted.  An installed uv already meets the requirement; updating it is
    the operator's call, like the Python patch version.
    """
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not available")
    if sys.platform == "win32" and "system32" in Path(bash).as_posix().lower():
        pytest.skip("WSL's bash cannot read the Windows paths this harness passes")
    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    log = tmp_path / "uv.log"
    _write_executable(
        stub_bin / "uv",
        """\
#!/bin/sh
printf '%s\\n' "$*" >> "$UV_LOG"
""",
    )
    function_file = tmp_path / "function.sh"
    function_file.write_text(
        _shell_functions(SHELL.read_text(encoding="utf-8"), "ensure_uv"),
        encoding="utf-8",
    )
    harness = tmp_path / "harness.sh"
    harness.write_text(
        """\
set -u
say() { :; }
refresh_path() { :; }
record_owned() { :; }
die() { printf 'error: %s\\n' "$*" >&2; exit 2; }
stage() { local message=$1; shift; "$@"; }
. "$FUNCTION_FILE"
ensure_uv
""",
        encoding="utf-8",
    )

    result = subprocess.run(
        [bash, str(harness)],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": f"{stub_bin}:/usr/bin:/bin",
            "FUNCTION_FILE": str(function_file),
            "UV_LOG": str(log),
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert not log.exists(), log.read_text(encoding="utf-8")


def test_ensure_shell_path_reaches_the_users_next_shell(tmp_path: Path) -> None:
    """**`uv tool update-shell` skips the shell it exists for.**

    It treats the tool directory as handled when it is on this process's PATH,
    and `refresh_path` always put it there: a fresh install wrote nothing, so
    the next terminal could not resolve `slife2` or `credstore`.  The env file
    and its source line are the ones astral's installer writes; the function
    is idempotent, so a reinstall adds no second line.
    """
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not available")
    if sys.platform == "win32" and "system32" in Path(bash).as_posix().lower():
        pytest.skip("WSL's bash cannot read the Windows paths this harness passes")
    text = SHELL.read_text(encoding="utf-8")
    match = re.search(
        r"^ensure_shell_path\(\) \{.*?^\}", text, re.MULTILINE | re.DOTALL
    )
    assert match, "ensure_shell_path is missing from install.sh"
    function_file = tmp_path / "function.sh"
    function_file.write_text(match.group(0) + "\n", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    (home / ".bashrc").write_text("# bashrc\n", encoding="utf-8")
    (home / ".zshrc").write_text("# zshrc\n", encoding="utf-8")
    harness = tmp_path / "harness.sh"
    harness.write_text(
        """\
set -u
. "$FUNCTION_FILE"
ensure_shell_path
ensure_shell_path
""",
        encoding="utf-8",
    )

    result = subprocess.run(
        [bash, str(harness)],
        capture_output=True,
        text=True,
        env={**os.environ, "HOME": str(home), "FUNCTION_FILE": str(function_file)},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    env_file = home / ".local" / "bin" / "env"
    assert env_file.is_file()
    if sys.platform != "win32":
        # Windows has no POSIX mode bits: `stat` reports 0o666, and Git Bash
        # treats a shebang script as executable whether or not `chmod` ran.
        assert env_file.stat().st_mode & 0o111, "the env file is executable"
    assert 'export PATH="$HOME/.local/bin:$PATH"' in env_file.read_text(
        encoding="utf-8"
    )
    for rc in (home / ".bashrc", home / ".zshrc"):
        lines = rc.read_text(encoding="utf-8").splitlines()
        assert lines.count('. "$HOME/.local/bin/env"') == 1, lines


def test_the_installer_names_the_file_a_stale_terminal_must_source(
    tmp_path: Path,
) -> None:
    """**The parent shell's PATH cannot be changed by a child process.**

    A terminal that started before the install keeps its PATH, so `slife2`
    stays unresolved there even though a new terminal works.  The last lines
    name the file to source, and only when the installing shell was stale.
    """
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not available")
    if sys.platform == "win32" and "system32" in Path(bash).as_posix().lower():
        pytest.skip("WSL's bash cannot read the Windows paths this harness passes")
    text = SHELL.read_text(encoding="utf-8")
    functions = []
    for name in ("shell_rc", "print_next"):
        match = re.search(rf"^{name}\(\) \{{.*?^\}}", text, re.MULTILINE | re.DOTALL)
        assert match, f"{name} is missing from install.sh"
        functions.append(match.group(0))
    function_file = tmp_path / "function.sh"
    function_file.write_text("\n".join(functions) + "\n", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    harness = tmp_path / "harness.sh"
    harness.write_text(
        """\
set -u
say() { printf '%s\\n' "$*"; }
print_program_hints() { :; }
print_credentials() { :; }
FAILED=0
PY=/bin/false
MODE=tool
HOME_DIR=/tmp/home
PATH_READY=$READY
SHELL=/bin/bash
. "$FUNCTION_FILE"
print_next
""",
        encoding="utf-8",
    )

    def run(ready: str) -> str:
        result = subprocess.run(
            [bash, str(harness)],
            capture_output=True,
            text=True,
            env={
                **os.environ,
                "FUNCTION_FILE": str(function_file),
                "READY": ready,
                "HOME": str(home),
            },
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    # Git Bash converts HOME to its own spelling (`/c/...`), so the expected
    # line is built from the shell's view rather than from the Python path.
    shell_home = subprocess.run(
        [bash, "-c", 'printf "%s" "$HOME"'],
        capture_output=True,
        text=True,
        env={**os.environ, "HOME": str(home)},
    ).stdout
    stale = run("0")
    assert "  run:     slife2" in stale
    assert f"source {shell_home}/.bashrc" in stale, stale
    assert "started before the install" in stale
    fresh = run("1")
    assert "started before the install" not in fresh


def test_both_installers_detect_a_stalled_download() -> None:
    """The shell and the PowerShell downloaders carry the same options."""
    for path in (SHELL, POWERSHELL):
        text = path.read_text(encoding="utf-8")
        assert "--retry 5" in text, path.name
        assert "--connect-timeout 15" in text, path.name
        assert "--speed-limit 10240" in text, path.name
        assert "--speed-time 30" in text, path.name


def test_both_installers_name_a_terminal_that_predates_them() -> None:
    """The installer cannot change the shell that invoked it; both say so."""
    for path in (SHELL, POWERSHELL):
        assert "started before the install" in path.read_text(encoding="utf-8"), (
            path.name
        )


#: The `context.yaml` a shipped source carries beside its `slife2.yaml`;
#: `require` loads the shipped slife2.yaml, which refuses a home without one.
CONTEXT_YAML = """\
version: 2
tool_schema:
  tool_load:
    policy: default
    policies:
      default:
        kind: autoload_unload
messages:
  tool_result:
    policy: keep_head_dump
    policies:
      keep_head_dump:
        kind: keep_head_dump
  live_context:
    policy: dual_granularity
    policies:
      dual_granularity:
        kind: dual_granularity
"""


def _requirements(
    source: Path, home: Path | None = None
) -> subprocess.CompletedProcess[str]:
    """Run `require`; *source* holds the shipped config, *home* the skills.

    The two are one directory in a checkout and separate for an installed home;
    a test that does not build a home gets the source as both.  A source with
    a `slife2.yaml` gets the `context.yaml` a shipped release carries beside
    it, unless the test wrote one.
    """
    context = source / "context.yaml"
    if (source / "slife2.yaml").is_file() and not context.exists():
        context.write_text(CONTEXT_YAML, encoding="utf-8")
    # The helper writes UTF-8 on every platform (a `cli:` hint may be any
    # language); `text=True` alone would decode it with the Windows code page.
    return subprocess.run(
        [
            sys.executable,
            str(HELPER),
            "require",
            "--source",
            str(source),
            "--home",
            str(home if home is not None else source),
        ],
        capture_output=True,
        encoding="utf-8",
        cwd=ROOT,
    )


def test_requirements_cover_the_shipped_configuration() -> None:
    result = _requirements(ROOT)
    assert result.returncode == 0, result.stderr
    named = {
        line.split("\t", 1)[0] for line in result.stdout.splitlines() if line.strip()
    }
    assert {
        "uv",
        "python",
        "python3",
        "mosquitto",
        "cloudflared",
        "ssh",
        "npx",
        "uvx",
        "yt-dlp",
        "browser-harness",
        "rg",
        "cua-driver",
    } <= named


def test_the_installers_run_slife2_as_a_module() -> None:
    """**Never the console script.**  `slife2 --help` is a path lookup, and a
    stale shim or a profile function on that name can run the TUI instead of
    answering the flag — which is an installation that starts the stack.  The
    module is this environment's code, and argparse owns the flag.
    """
    for path in (SHELL, POWERSHELL):
        text = path.read_text(encoding="utf-8")
        assert "-m slife2 --help" in text, path.name
        assert re.search(r"^\s*(?:&\s*)?slife2 --help", text, re.MULTILINE) is None, (
            f"{path.name} invokes the console script"
        )


def test_invoke_quiet_judges_a_native_command_by_its_exit_code(
    tmp_path: Path,
) -> None:
    """A native warning on stderr is output, not a failed command.

    Windows PowerShell 5.1 turns redirected native stderr into an error record;
    with the installer's `$ErrorActionPreference = 'Stop'`, uv's experimental
    warning stopped `Invoke-Quiet` and failed the Python install.
    """
    if sys.platform != "win32":
        pytest.skip("the installer's PowerShell host is Windows")
    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("Windows PowerShell is not available")

    text = POWERSHELL.read_text(encoding="utf-8")
    match = re.search(r"^function Invoke-Quiet.*?^\}", text, re.MULTILINE | re.DOTALL)
    assert match, "Invoke-Quiet is missing from install.ps1"
    function_file = tmp_path / "function.ps1"
    function_file.write_text(match.group(0) + "\n", encoding="utf-8")
    harness = tmp_path / "harness.ps1"
    harness.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        f". '{function_file}'\n"
        "$ok = Invoke-Quiet { cmd /c 'echo native-warning 1>&2 & exit /b 0' }\n"
        'Write-Output "RESULT=$ok"\n',
        encoding="utf-8",
    )

    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        capture_output=True,
        text=True,
    )

    assert "RESULT=True" in result.stdout, result.stdout + result.stderr


def test_uv_tool_list_tolerates_a_warning_on_stderr(tmp_path: Path) -> None:
    """**A malformed tool is a warning, not a failed command.**

    `uv tool list` exits 0 but writes the warning to stderr.  Under the
    installer's `$ErrorActionPreference = 'Stop'`, Windows PowerShell 5.1
    turns a redirected stderr line into an error record, and that warning
    aborted the install before `uv tool install` ran.
    """
    if sys.platform != "win32":
        pytest.skip("the installer's PowerShell host is Windows")
    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("Windows PowerShell is not available")

    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    (stub_bin / "uv.cmd").write_text(
        "@echo off\r\n"
        "echo warning: Ignoring malformed tool `qd-evolve` 1>&2\r\n"
        "echo slife2 v0.1.0\r\n"
        "echo - slife2.exe\r\n"
        "exit /b 0\r\n",
        encoding="utf-8",
    )

    text = POWERSHELL.read_text(encoding="utf-8")
    match = re.search(r"^function Get-UvTools.*?^\}", text, re.MULTILINE | re.DOTALL)
    assert match, "Get-UvTools is missing from install.ps1"
    function_file = tmp_path / "function.ps1"
    function_file.write_text(match.group(0) + "\n", encoding="utf-8")
    harness = tmp_path / "harness.ps1"
    harness.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        f". '{function_file}'\n"
        f"$env:PATH = '{stub_bin};' + $env:PATH\n"
        "$tools = Get-UvTools\n"
        'Write-Output ("TOOLS=" + ($tools -join "|"))\n',
        encoding="utf-8",
    )

    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "TOOLS=slife2 v0.1.0|- slife2.exe" in result.stdout, (
        result.stdout + result.stderr
    )


def _powershell_function(text: str, name: str) -> str:
    match = re.search(
        rf"^function {re.escape(name)}.*?^\}}", text, re.MULTILINE | re.DOTALL
    )
    assert match, f"{name} is missing from install.ps1"
    return match.group(0)


def test_cloudflared_makes_its_tools_directory(tmp_path: Path) -> None:
    """**curl writes the file, not the directory.**

    On a machine that has never had a `~/.local` install,
    `%LOCALAPPDATA%\\slife2\\tools` does not exist, and curl exits 23 without
    creating it — the install then reports cloudflared missing.
    """
    if sys.platform != "win32":
        pytest.skip("the installer's PowerShell host is Windows")
    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("Windows PowerShell is not available")

    local = tmp_path / "LocalAppData"
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    function_file = tmp_path / "function.ps1"
    function_file.write_text(
        _powershell_function(
            POWERSHELL.read_text(encoding="utf-8"), "Ensure-Cloudflared"
        )
        + "\n",
        encoding="utf-8",
    )
    harness = tmp_path / "harness.ps1"
    harness.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "function Say([string]$Message) { }\n"
        "function Fail([string]$Message) { throw $Message }\n"
        "function Add-UserPath([string]$Path) { }\n"
        "function Update-ProcessPath { }\n"
        "function Add-Owned([string]$Manager, [string]$Package, [string]$Tool) { }\n"
        "function Get-RemoteFile([string]$Url, [string]$Path) {\n"
        "    [IO.File]::WriteAllBytes($Path, [Text.Encoding]::ASCII.GetBytes('stub'))\n"
        "    return $true\n"
        "}\n"
        f"$env:LOCALAPPDATA = '{local}'\n"
        f"$env:PATH = '{stub_bin}'\n"
        f". '{function_file}'\n"
        "Ensure-Cloudflared\n"
        'Write-Output ("TARGET=" + (Test-Path '
        f"(Join-Path $env:LOCALAPPDATA 'slife2\\tools\\cloudflared.exe')))\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "TARGET=True" in result.stdout, result.stdout + result.stderr


def test_cloudflared_keeps_a_working_copy_when_the_refresh_fails(
    tmp_path: Path,
) -> None:
    """**A failed refresh must not report a binary that still runs as missing.**

    GitHub's release CDN answered 504 for every asset while the rest of
    github.com worked, and a reinstall then failed on cloudflared although
    `%LOCALAPPDATA%\\slife2\\tools\\cloudflared.exe` was installed and ran.
    The download is staged beside the target, so a failed refresh also leaves
    the working copy untouched.
    """
    if sys.platform != "win32":
        pytest.skip("the installer's PowerShell host is Windows")
    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("Windows PowerShell is not available")

    local = tmp_path / "LocalAppData"
    tools = local / "slife2" / "tools"
    tools.mkdir(parents=True)
    target = tools / "cloudflared.exe"
    target.write_bytes(b"working-binary")
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    function_file = tmp_path / "function.ps1"
    function_file.write_text(
        _powershell_function(
            POWERSHELL.read_text(encoding="utf-8"), "Ensure-Cloudflared"
        )
        + "\n",
        encoding="utf-8",
    )
    harness = tmp_path / "harness.ps1"
    harness.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "function Say([string]$Message) { }\n"
        "function Fail([string]$Message) { throw $Message }\n"
        "function Add-UserPath([string]$Path) { }\n"
        "function Update-ProcessPath { }\n"
        "function Add-Owned([string]$Manager, [string]$Package, [string]$Tool) { }\n"
        "function Get-RemoteFile([string]$Url, [string]$Path) {\n"
        "    [IO.File]::WriteAllBytes($Path, [Text.Encoding]::ASCII.GetBytes('partial'))\n"
        "    return $false\n"
        "}\n"
        f"$env:LOCALAPPDATA = '{local}'\n"
        f"$env:PATH = '{stub_bin}'\n"
        f". '{function_file}'\n"
        "Ensure-Cloudflared\n"
        f'Write-Output ("BODY=" + [IO.File]::ReadAllText('
        f"(Join-Path $env:LOCALAPPDATA 'slife2\\tools\\cloudflared.exe')))\n"
        'Write-Output ("STAGED=" + @(Get-ChildItem (Join-Path $env:LOCALAPPDATA '
        "'slife2\\tools') -Filter '.cloudflared.*').Count)\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "BODY=working-binary" in result.stdout, result.stdout + result.stderr
    assert "STAGED=0" in result.stdout, result.stdout + result.stderr


def test_seed_reports_where_the_shipped_configuration_went(tmp_path: Path) -> None:
    """**The helper's lines are the install's report.**

    `Invoke-Install` is called as `$code = Invoke-Install`, and an assignment
    captures everything a function writes to the success stream — a native
    process's stdout included.  The seed report was therefore invisible on
    Windows: `slife2-deprecated.yaml` appeared in the home with no message.
    """
    if sys.platform != "win32":
        pytest.skip("the installer's PowerShell host is Windows")
    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("Windows PowerShell is not available")

    source = tmp_path / "source"
    source.mkdir()
    (source / "slife2.yaml").write_text("providers: {}\n", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    (home / "slife2.yaml").write_text("providers: {live: true}\n", encoding="utf-8")

    function_file = tmp_path / "function.ps1"
    function_file.write_text(
        _powershell_function(POWERSHELL.read_text(encoding="utf-8"), "Seed-Config")
        + "\n",
        encoding="utf-8",
    )
    harness = tmp_path / "harness.ps1"
    harness.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "function Say([string]$Message) { Write-Host $Message }\n"
        "function Die([string]$Message) { throw $Message }\n"
        "$script:Mode = 'tool'\n"
        f"$script:SourceDir = '{source}'\n"
        f"$script:HomeDir = '{home}'\n"
        f"$script:Py = '{sys.executable}'\n"
        f"$script:Helper = '{ROOT / 'scripts' / 'install_helper.py'}'\n"
        f". '{function_file}'\n"
        "$captured = Seed-Config\n"
        'Write-Output ("CAPTURED=" + @($captured).Count)\n',
        encoding="utf-8",
    )

    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "slife2-deprecated.yaml" in result.stdout, result.stdout + result.stderr
    assert "CAPTURED=0" in result.stdout, result.stdout + result.stderr


def _ensure_python_function(path: Path) -> str:
    name = "Ensure-Python" if path.suffix == ".ps1" else "ensure_python"
    pattern = (
        rf"^function {re.escape(name)}.*?^\}}"
        if path.suffix == ".ps1"
        else rf"^{name}\(\) \{{.*?^\}}"
    )
    text = path.read_text(encoding="utf-8")
    match = re.search(pattern, text, re.MULTILINE | re.DOTALL)
    assert match, f"{name} is missing from {path.name}"
    functions = [match.group(0)]
    if path.suffix == ".sh":
        # The same predicate the PowerShell side runs: a `python3` that starts.
        helper = re.search(
            r"^python3_runs\(\) \{.*?^\}", text, re.MULTILINE | re.DOTALL
        )
        assert helper, "python3_runs is missing from install.sh"
        functions.insert(0, helper.group(0))
    return "\n".join(functions) + "\n"


def test_the_shell_installer_falls_back_for_a_uv_without_default(
    tmp_path: Path,
) -> None:
    """**`--default` was preview-only in uv 0.7.**

    A uv that predates the flag rejects the whole command, so the installer
    must still put Python 3.13 in place rather than dying on a flag it does
    not know.
    """
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not available")
    if sys.platform == "win32" and "system32" in Path(bash).as_posix().lower():
        # WSL's alias translates Windows path operands into Linux paths, so the
        # harness and its env files arrive without their separators.  The test
        # needs a bash that can read Windows paths — Git Bash, as CI has.
        pytest.skip("WSL's bash cannot read the Windows paths this harness passes")

    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    _write_executable(
        stub_bin / "uv",
        """\
#!/bin/sh
printf '%s\\n' "$*" >> "$UV_LOG"
for arg in "$@"; do
    [ "$arg" = "--preview" ] && exit 0
done
exit 1
""",
    )
    _write_executable(stub_bin / "python3", "#!/bin/sh\nexit 0\n")

    function_file = tmp_path / "function.sh"
    function_file.write_text(_ensure_python_function(SHELL), encoding="utf-8")
    harness = tmp_path / "harness.sh"
    harness.write_text(
        """\
set -u
PLATFORM=linux
say() { :; }
refresh_path() { :; }
stage() { local message=$1; shift; "$@"; }
die() { printf 'error: %s\\n' "$*" >&2; exit 2; }
. "$FUNCTION_FILE"
ensure_python
""",
        encoding="utf-8",
    )
    log = tmp_path / "uv.log"

    result = subprocess.run(
        [bash, str(harness)],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": f"{stub_bin}:{os.environ['PATH']}",
            "FUNCTION_FILE": str(function_file),
            "UV_LOG": str(log),
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert log.read_text(encoding="utf-8").splitlines() == [
        "python find 3.13 --no-python-downloads",
        "python install 3.13 --default",
        "python install 3.13 --preview --default",
    ]


def test_the_shell_installer_leaves_an_installed_python_alone(tmp_path: Path) -> None:
    """**Installing is not upgrading.**

    `uv python install --upgrade` fetched the latest 3.13 patch on every run,
    and uv keeps the patch it replaced because a virtualenv may still point
    into it: three runs over a few months left 3.13.14, 3.13.16 and 3.13.18
    behind, ~110 MB each.  A 3.13 that is already there is the requirement, so
    the step says so and starts no install.
    """
    bash = _bash()
    if bash is None:
        pytest.skip("bash is not available")
    if sys.platform == "win32" and "system32" in Path(bash).as_posix().lower():
        pytest.skip("WSL's bash cannot read the Windows paths this harness passes")

    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    _write_executable(
        stub_bin / "uv",
        """\
#!/bin/sh
printf '%s\\n' "$*" >> "$UV_LOG"
case "$*" in
    "python find 3.13 --no-python-downloads") exit 0 ;;
esac
exit 1
""",
    )
    _write_executable(stub_bin / "python3", "#!/bin/sh\nexit 0\n")

    function_file = tmp_path / "function.sh"
    function_file.write_text(_ensure_python_function(SHELL), encoding="utf-8")
    harness = tmp_path / "harness.sh"
    harness.write_text(
        """\
set -u
PLATFORM=linux
say() { printf '%s\\n' "$*"; }
refresh_path() { :; }
stage() { local message=$1; shift; "$@"; }
die() { printf 'error: %s\\n' "$*" >&2; exit 2; }
. "$FUNCTION_FILE"
ensure_python
""",
        encoding="utf-8",
    )
    log = tmp_path / "uv.log"

    result = subprocess.run(
        [bash, str(harness)],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": f"{stub_bin}:{os.environ.get('PATH', '')}",
            "FUNCTION_FILE": str(function_file),
            "UV_LOG": str(log),
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Python 3.13 is already installed" in result.stdout
    assert log.read_text(encoding="utf-8").splitlines() == [
        "python find 3.13 --no-python-downloads"
    ]


def test_the_powershell_installer_falls_back_for_a_uv_without_default(
    tmp_path: Path,
) -> None:
    """The Windows half of the same fallback."""
    if sys.platform != "win32":
        pytest.skip("the installer's PowerShell host is Windows")
    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("Windows PowerShell is not available")

    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    (stub_bin / "uv.cmd").write_text(
        "@echo off\r\n"
        'echo %*>>"%UV_LOG%"\r\n'
        'echo %* | findstr /c:"--preview" >nul && exit /b 0\r\n'
        "exit /b 1\r\n",
        encoding="utf-8",
    )
    (stub_bin / "python3.cmd").write_text(
        "@echo off\r\nexit /b 0\r\n", encoding="utf-8"
    )

    text = POWERSHELL.read_text(encoding="utf-8")
    quiet = re.search(r"^function Invoke-Quiet.*?^\}", text, re.MULTILINE | re.DOTALL)
    assert quiet, "Invoke-Quiet is missing from install.ps1"
    function_file = tmp_path / "function.ps1"
    function_file.write_text(
        quiet.group(0)
        + "\n"
        + _powershell_function(text, "Start-DotSpinner")
        + "\n"
        + _powershell_function(text, "Stop-DotSpinner")
        + "\n"
        + _powershell_function(text, "Test-Python3")
        + "\n"
        + _ensure_python_function(POWERSHELL),
        encoding="utf-8",
    )
    harness = tmp_path / "harness.ps1"
    harness.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "function Say([string]$Message) { }\n"
        "function Update-ProcessPath { }\n"
        # The real Add-UserPath writes the caller's user PATH; the harness must
        # not.
        "function Add-UserPath([string]$Directory) { }\n"
        "function Die([string]$Message) { throw $Message }\n"
        f". '{function_file}'\n"
        f"$env:PATH = '{stub_bin};' + $env:PATH\n"
        "Ensure-Python\n"
        'Write-Output "RESULT=$?"\n',
        encoding="utf-8",
    )
    log = tmp_path / "uv.log"

    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        capture_output=True,
        text=True,
        env={**os.environ, "UV_LOG": str(log)},
    )

    assert "RESULT=True" in result.stdout, result.stdout + result.stderr
    assert log.read_text(encoding="utf-8").splitlines() == [
        "python find 3.13 --no-python-downloads",
        "python install 3.13 --default",
        "python install 3.13 --preview --default",
    ]


def test_the_powershell_installer_leaves_an_installed_python_alone(
    tmp_path: Path,
) -> None:
    """The Windows half of the same rule: a present 3.13 is not reinstalled."""
    if sys.platform != "win32":
        pytest.skip("the installer's PowerShell host is Windows")
    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("Windows PowerShell is not available")

    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    (stub_bin / "uv.cmd").write_text(
        "@echo off\r\n"
        'echo %*>>"%UV_LOG%"\r\n'
        'echo %* | findstr /c:"python find" >nul && exit /b 0\r\n'
        "exit /b 1\r\n",
        encoding="utf-8",
    )
    (stub_bin / "python3.cmd").write_text(
        "@echo off\r\nexit /b 0\r\n", encoding="utf-8"
    )

    text = POWERSHELL.read_text(encoding="utf-8")
    quiet = re.search(r"^function Invoke-Quiet.*?^\}", text, re.MULTILINE | re.DOTALL)
    assert quiet, "Invoke-Quiet is missing from install.ps1"
    function_file = tmp_path / "function.ps1"
    function_file.write_text(
        quiet.group(0)
        + "\n"
        + _powershell_function(text, "Start-DotSpinner")
        + "\n"
        + _powershell_function(text, "Stop-DotSpinner")
        + "\n"
        + _powershell_function(text, "Test-Python3")
        + "\n"
        + _ensure_python_function(POWERSHELL),
        encoding="utf-8",
    )
    harness = tmp_path / "harness.ps1"
    harness.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "function Say([string]$Message) { Write-Output $Message }\n"
        "function Update-ProcessPath { }\n"
        "function Add-UserPath([string]$Directory) { }\n"
        "function Die([string]$Message) { throw $Message }\n"
        f". '{function_file}'\n"
        f"$env:PATH = '{stub_bin};' + $env:PATH\n"
        "Ensure-Python\n"
        'Write-Output "RESULT=$?"\n',
        encoding="utf-8",
    )
    log = tmp_path / "uv.log"

    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        capture_output=True,
        text=True,
        env={**os.environ, "UV_LOG": str(log)},
    )

    assert "RESULT=True" in result.stdout, result.stdout + result.stderr
    assert "Python 3.13 is already installed" in result.stdout
    assert log.read_text(encoding="utf-8").splitlines() == [
        "python find 3.13 --no-python-downloads"
    ]


def test_python3_means_a_name_that_runs(tmp_path: Path) -> None:
    """**`Get-Command python3` answers yes for the Windows Store's stub.**

    A stock Windows 11 ships `%LOCALAPPDATA%\\Microsoft\\WindowsApps\\python3.exe`,
    which is on PATH and exits 9009 with "Python was not found".  The installer
    took that for an installed interpreter and failed later, at the one check
    that actually runs the command.  Being on PATH is not the question; running
    is.
    """
    if sys.platform != "win32":
        pytest.skip("the installer's PowerShell host is Windows")
    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("Windows PowerShell is not available")

    text = POWERSHELL.read_text(encoding="utf-8")
    function_file = tmp_path / "function.ps1"
    function_file.write_text(
        _powershell_function(text, "Test-Python3"), encoding="utf-8"
    )

    store_bin = tmp_path / "store-bin"
    store_bin.mkdir()
    (store_bin / "python3.cmd").write_text(
        "@echo off\r\n"
        "echo Python was not found; run without arguments to install from the "
        "Microsoft Store 1>&2\r\n"
        "exit /b 9009\r\n",
        encoding="utf-8",
    )
    real_bin = tmp_path / "real-bin"
    real_bin.mkdir()
    (real_bin / "python3.cmd").write_text(
        "@echo off\r\necho Python 3.13.0\r\nexit /b 0\r\n", encoding="utf-8"
    )

    harness = tmp_path / "harness.ps1"
    harness.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        f". '{function_file}'\n"
        f"$env:PATH = '{store_bin};' + $env:PATH\n"
        'Write-Output ("STORE=" + (Test-Python3))\n'
        f"$env:PATH = '{real_bin};' + $env:PATH\n"
        'Write-Output ("REAL=" + (Test-Python3))\n',
        encoding="utf-8",
    )

    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        capture_output=True,
        text=True,
    )

    assert "STORE=False" in result.stdout, result.stdout + result.stderr
    assert "REAL=True" in result.stdout, result.stdout + result.stderr


def test_the_powershell_installer_puts_its_directory_first(tmp_path: Path) -> None:
    """**A name resolves by the first PATH entry that holds it.**

    `.local\\bin` is where uv writes the tool shims and the `--default` Python
    launchers.  When it already appeared in the user PATH but behind
    `%LOCALAPPDATA%\\Microsoft\\WindowsApps`, adding it only when absent left
    the Store's `python3.exe` alias winning in every new shell.
    """
    powershell = shutil.which("powershell") or shutil.which("pwsh")
    if powershell is None:
        pytest.skip("PowerShell is not available")

    text = POWERSHELL.read_text(encoding="utf-8")
    function_file = tmp_path / "function.ps1"
    function_file.write_text(
        _powershell_function(text, "Get-PathWithDirectoryFirst"), encoding="utf-8"
    )
    harness = tmp_path / "harness.ps1"
    harness.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        f". '{function_file}'\n"
        "$path = 'C:\\Dev\\bin;C:\\Users\\me\\AppData\\Local\\Microsoft\\WindowsApps;"
        "C:\\Users\\me\\.local\\bin'\n"
        "Write-Output (Get-PathWithDirectoryFirst $path 'C:\\Users\\me\\.local\\bin')\n"
        "Write-Output (Get-PathWithDirectoryFirst '' 'C:\\Users\\me\\.local\\bin')\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    first, second = result.stdout.splitlines()[-2:]
    assert first == (
        "C:\\Users\\me\\.local\\bin;C:\\Dev\\bin;"
        "C:\\Users\\me\\AppData\\Local\\Microsoft\\WindowsApps"
    ), first
    assert second == "C:\\Users\\me\\.local\\bin", second


def test_a_stage_shows_liveness_while_the_command_runs(tmp_path: Path) -> None:
    """**A stage's output is in a log, so the line itself has to move.**

    install.sh's `stage` prints a dot a second while the command runs.  The
    PowerShell side printed the step's message and then nothing until the
    command ended, which is indistinguishable from a hung install — the
    question a first run on Windows actually produced.
    """
    if sys.platform != "win32":
        pytest.skip("the installer's PowerShell host is Windows")
    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("Windows PowerShell is not available")

    text = POWERSHELL.read_text(encoding="utf-8")
    function_file = tmp_path / "function.ps1"
    function_file.write_text(
        _powershell_function(text, "Start-DotSpinner")
        + "\n"
        + _powershell_function(text, "Stop-DotSpinner"),
        encoding="utf-8",
    )
    harness = tmp_path / "harness.ps1"
    harness.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        f". '{function_file}'\n"
        "Write-Host '  working' -NoNewline\n"
        "$spinner = Start-DotSpinner\n"
        "Start-Sleep -Milliseconds 2400\n"
        "Stop-DotSpinner $spinner\n"
        "Write-Host 'DONE'\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    line = result.stdout.splitlines()[0]
    assert line.startswith("  working"), result.stdout
    dots = line[len("  working") : line.index("DONE")]
    assert dots and set(dots) == {"."}, result.stdout


def test_an_inline_installer_run_returns_to_the_caller(tmp_path: Path) -> None:
    """**`irm ... | iex` runs in the caller's shell.**

    The installer used to `exit 0` when it finished, which closes the
    PowerShell window or pane the command was pasted into — Windows Terminal
    then switches to another window, which looks like something was started.
    A dry run is the cheapest path through the same dispatch.
    """
    if sys.platform != "win32":
        pytest.skip("the PowerShell installer runs on Windows")
    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("Windows PowerShell is not available")

    harness = tmp_path / "harness.ps1"
    harness.write_text(
        "$text = '$args = @(''--dry-run'')' + [Environment]::NewLine + "
        f"(Get-Content '{POWERSHELL}' -Raw)\n"
        "iex $text\n"
        "Write-Output 'AFTER'\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )

    assert "AFTER" in result.stdout, result.stdout + result.stderr


def test_the_installers_announce_extraction_the_same_way() -> None:
    """One step, one line — and the Windows extraction stays quiet."""
    for path in (SHELL, POWERSHELL):
        assert "extracting slife2" in path.read_text(encoding="utf-8"), path.name
    powershell = POWERSHELL.read_text(encoding="utf-8")
    assert re.search(r"^\s*Expand-Archive\b", powershell, re.MULTILINE) is None, (
        "Expand-Archive redraws the console; the .NET extraction is quiet"
    )


def test_requirements_report_unknown_commands_with_their_source(
    tmp_path: Path,
) -> None:
    (tmp_path / "slife2.yaml").write_text(
        REQUIRED + "mcp:\n  mystery:\n    command: no-such-tool\n"
        "cli:\n  yt:\n    command: yt-dlp\n",
        encoding="utf-8",
    )
    result = _requirements(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "no-such-tool\tmcp:mystery" in result.stdout
    assert "yt-dlp\tcli:yt" in result.stdout


def test_requirements_carry_a_cli_install_hint(tmp_path: Path) -> None:
    """A `cli:` entry's install line is a prompt, not an installer.

    The helper prints it as a third field so both installers can show it for a
    program they cannot provide themselves, the way they show `credstore set`
    for a credential.  The field is left off when another family names the same
    program — a server's dependency is required, not optional — and when the
    entry carries no install line, because there is nothing to print.
    """
    (tmp_path / "slife2.yaml").write_text(
        REQUIRED + "mcp:\n"
        "  mystery:\n"
        "    command: no-such-tool\n"
        "cli:\n"
        "  hunt:\n"
        "    command: no-such-tool --fast\n"
        "    install: brew install no-such-tool\n"
        "  rg:\n"
        "    command: rg\n"
        "    install: choco install ripgrep\n"
        "  plain:\n"
        "    command: no-such-tool-plain\n",
        encoding="utf-8",
    )
    result = _requirements(tmp_path)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert "no-such-tool\tcli:hunt,mcp:mystery" in lines
    assert "rg\tcli:rg\tchoco install ripgrep" in lines
    assert "no-such-tool-plain\tcli:plain" in lines


def test_the_installers_print_install_hints_without_failing() -> None:
    """Both scripts end with the same section for a program's own install line."""
    phrase = "programs: install the ones you have not set up:"
    for path in (SHELL, POWERSHELL):
        assert phrase in path.read_text(encoding="utf-8"), path.name


def test_secrets_lists_every_reference(tmp_path: Path) -> None:
    """The installer's hint, read off the file rather than resolved.

    The same credential named twice is one line with both places.
    """
    (tmp_path / "slife2.yaml").write_text(
        "providers:\n"
        "  main:\n"
        "    api_key: ${MAIN_KEY}\n"
        "mcp:\n"
        "  serper:\n"
        "    env:\n"
        "      SERPER_API_KEY: ${SERPER_API_KEY}\n"
        "skills:\n"
        "  search:\n"
        "    env:\n"
        "      SERPER_API_KEY: ${SERPER_API_KEY}\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, str(HELPER), "secrets", "--source", str(tmp_path)],
        capture_output=True,
        encoding="utf-8",
        cwd=ROOT,
    )

    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert "MAIN_KEY\tproviders.main.api_key" in lines
    assert (
        "SERPER_API_KEY\tmcp.serper.env.SERPER_API_KEY, "
        "skills.search.env.SERPER_API_KEY" in lines
    )


def test_secrets_reads_the_shipped_source_not_the_home(tmp_path: Path) -> None:
    """**The credential hints are the shipped release's, not the home's.**

    The home's `slife2.yaml` may still name a credential the release dropped;
    suggesting `credstore set` for it would chase a key nothing reads anymore.
    The hints come from the same shipped source as the requirements.
    """
    home = tmp_path / "home"
    home.mkdir()
    (home / "slife2.yaml").write_text(
        "providers:\n  main:\n    api_key: ${OLD_KEY}\n", encoding="utf-8"
    )
    source = tmp_path / "source"
    source.mkdir()
    (source / "slife2.yaml").write_text(
        "providers:\n  main:\n    api_key: ${NEW_KEY}\n", encoding="utf-8"
    )

    result = subprocess.run(
        [sys.executable, str(HELPER), "secrets", "--source", str(source)],
        capture_output=True,
        encoding="utf-8",
        cwd=ROOT,
    )

    assert result.returncode == 0, result.stderr
    assert "NEW_KEY\tproviders.main.api_key" in result.stdout
    assert "OLD_KEY" not in result.stdout


def test_both_installers_take_credentials_from_the_shipped_source() -> None:
    """The credential hints read the shipped source, like the requirements."""
    for path in (SHELL, POWERSHELL):
        text = path.read_text(encoding="utf-8")
        assert "secrets --source" in text, path.name
        assert "secrets --home" not in text, path.name


def test_requirements_refuse_a_source_with_no_shipped_config(
    tmp_path: Path,
) -> None:
    """A release without its own `slife2.yaml` is incomplete, and this says so."""
    result = _requirements(tmp_path)

    assert result.returncode == 2
    assert "config file not found" in result.stderr


def test_requirements_refuse_a_malformed_shipped_config(tmp_path: Path) -> None:
    (tmp_path / "slife2.yaml").write_text("foo: [unclosed\n", encoding="utf-8")
    result = _requirements(tmp_path)

    assert result.returncode == 2
    assert "cannot read" in result.stderr


def test_requirements_never_read_the_homes_stale_config(tmp_path: Path) -> None:
    """**The installer's requirements are the shipped release's, not the home's.**

    The home's `slife2.yaml` is the server's file and may lag a release — here
    it is one the new build refuses.  An upgrade still installs what the source
    it is placing names, so the install cannot be stuck on a pending merge.
    """
    home = tmp_path / "home"
    home.mkdir()
    (home / "slife2.yaml").write_text(
        "context:\n  recall_page_limit: 0\n", encoding="utf-8"
    )
    source = tmp_path / "source"
    source.mkdir()
    (source / "slife2.yaml").write_text(
        REQUIRED + "cli:\n  hunt:\n    command: shipped-tool\n", encoding="utf-8"
    )

    result = _requirements(source, home)

    assert result.returncode == 0, result.stderr
    assert "shipped-tool\tcli:hunt" in result.stdout
    assert "context.recall_page_limit" not in result.stderr


def test_both_installers_take_requirements_from_the_shipped_source() -> None:
    """The helper's `--source` is the source dir both installers already know."""
    for path in (SHELL, POWERSHELL):
        text = path.read_text(encoding="utf-8")
        assert "require --source" in text, path.name
        assert "require --home" not in text, path.name


def _seed(source: Path, home: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    """Run `seed` with the bundle a real one carries: two configs and its guide.

    Every shipped bundle has `AGENTS.md` and `context.yaml` beside `slife2.yaml`;
    a fixture that omitted them would be seeding a bundle no installer produces
    — and would assert the warning path instead of the one users take.
    """
    guide = source.parent / "AGENTS.md"
    if not guide.exists():
        guide.write_text("shipped guide\n", encoding="utf-8")
    context = source.parent / "context.yaml"
    if not context.exists():
        context.write_text(CONTEXT_YAML, encoding="utf-8")
    return subprocess.run(
        [
            sys.executable,
            str(HELPER),
            "seed",
            "--source",
            str(source),
            "--home",
            str(home),
            *extra,
        ],
        capture_output=True,
        encoding="utf-8",
        cwd=ROOT,
    )


def test_seed_creates_a_missing_live_file(tmp_path: Path) -> None:
    source = tmp_path / "repo" / "slife2.yaml"
    source.parent.mkdir()
    source.write_text("shipped: true\n", encoding="utf-8")
    home = tmp_path / "home"

    result = _seed(source, home)

    assert result.returncode == 0, result.stderr
    assert (home / "slife2.yaml").read_text(encoding="utf-8") == "shipped: true\n"
    assert not (home / "slife2-deprecated.yaml").exists()


def test_seed_follows_the_release_for_the_context_policies(tmp_path: Path) -> None:
    """**`context.yaml` follows the release like `slife2.yaml`.**

    A changed home copy is replaced by the shipped one and kept as
    `context-deprecated.yaml`, so the definitions a release selects ship with
    the selection.
    """
    source = tmp_path / "repo" / "slife2.yaml"
    source.parent.mkdir()
    source.write_text("shipped: true\n", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    (home / "slife2.yaml").write_text("shipped: true\n", encoding="utf-8")
    (home / "context.yaml").write_text("mine: true\n", encoding="utf-8")

    result = _seed(source, home)

    assert result.returncode == 0, result.stderr
    assert (home / "context.yaml").read_text(encoding="utf-8") == CONTEXT_YAML
    assert (home / "context-deprecated.yaml").read_text(
        encoding="utf-8"
    ) == "mine: true\n"
    assert "context-deprecated.yaml" in result.stdout


def test_seed_follows_the_release_for_the_machine_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**The machine file follows the release like `slife2.yaml`.**

    A changed live file is replaced by the shipped one, and the previous copy is
    kept as `machine-deprecated.yaml` — a name slife2 never reads.
    """
    source = tmp_path / "repo" / "slife2.yaml"
    source.parent.mkdir()
    source.write_text("shipped: true\n", encoding="utf-8")
    (source.parent / "machine.yaml").write_text("servers: {}\n", encoding="utf-8")
    machine = tmp_path / "machine.yaml"
    monkeypatch.setenv("SLIFE2_MACHINE_CONFIG", str(machine))

    result = _seed(source, tmp_path / "home")
    assert result.returncode == 0, result.stderr
    assert machine.read_text(encoding="utf-8") == "servers: {}\n"

    machine.write_text("mine: true\n", encoding="utf-8")
    again = _seed(source, tmp_path / "home")
    assert again.returncode == 0, again.stderr
    assert machine.read_text(encoding="utf-8") == "servers: {}\n"
    assert (tmp_path / "machine-deprecated.yaml").read_text(
        encoding="utf-8"
    ) == "mine: true\n"
    assert "machine-deprecated.yaml" in again.stdout


def test_seed_replaces_a_changed_live_file_and_keeps_the_old_one(
    tmp_path: Path,
) -> None:
    """**A changed shipped configuration is the live one.**  The home's old
    file is not merged or left in place: it is renamed to
    `slife2-deprecated.yaml`, and the shipped file takes its name."""
    source = tmp_path / "repo" / "slife2.yaml"
    source.parent.mkdir()
    source.write_text("shipped: true\n", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    live = home / "slife2.yaml"
    live.write_text("mine: true\n", encoding="utf-8")

    result = _seed(source, home)

    assert result.returncode == 0, result.stderr
    assert live.read_text(encoding="utf-8") == "shipped: true\n"
    assert (home / "slife2-deprecated.yaml").read_text(
        encoding="utf-8"
    ) == "mine: true\n"
    assert "slife2-deprecated.yaml" in result.stdout


def test_seed_replaces_the_previous_deprecated_copy(tmp_path: Path) -> None:
    """Each upgrade keeps the configuration it replaced, not every one before."""
    source = tmp_path / "repo" / "slife2.yaml"
    source.parent.mkdir()
    source.write_text("shipped: v2\n", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    (home / "slife2.yaml").write_text("live: v1\n", encoding="utf-8")
    (home / "slife2-deprecated.yaml").write_text("older: v0\n", encoding="utf-8")

    result = _seed(source, home)

    assert result.returncode == 0, result.stderr
    assert (home / "slife2-deprecated.yaml").read_text(encoding="utf-8") == "live: v1\n"


def test_seed_dry_run_says_the_live_configuration_would_be_replaced(
    tmp_path: Path,
) -> None:
    source = tmp_path / "repo" / "slife2.yaml"
    source.parent.mkdir()
    source.write_text("shipped: true\n", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    live = home / "slife2.yaml"
    live.write_text("mine: true\n", encoding="utf-8")

    result = _seed(source, home, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "would rename" in result.stdout
    assert live.read_text(encoding="utf-8") == "mine: true\n"
    assert not (home / "slife2-deprecated.yaml").exists()


def test_seed_overwrites_the_guide(tmp_path: Path) -> None:
    """`AGENTS.md` is the system's delivery, overwritten like `skills/`.

    The guide is the model's, not the operator's: a reinstall replaces the
    home's copy with the shipped one and writes no reference beside it.
    """
    root = tmp_path / "repo"
    root.mkdir()
    source = root / "slife2.yaml"
    source.write_text("shipped: true\n", encoding="utf-8")
    (root / "AGENTS.md").write_text("shipped guide\n", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    (home / "slife2.yaml").write_text("shipped: true\n", encoding="utf-8")
    (home / "AGENTS.md").write_text("old guide\n", encoding="utf-8")

    result = _seed(source, home)

    assert result.returncode == 0, result.stderr
    assert (home / "AGENTS.md").read_text(encoding="utf-8") == "shipped guide\n"
    assert not (home / "AGENTS-default.md").exists()
    assert "overwrote" in result.stdout


def test_seed_creates_a_missing_guide(tmp_path: Path) -> None:
    """A home the installer made has both documents it requires."""
    root = tmp_path / "repo"
    root.mkdir()
    source = root / "slife2.yaml"
    source.write_text("shipped: true\n", encoding="utf-8")
    (root / "AGENTS.md").write_text("shipped guide\n", encoding="utf-8")
    home = tmp_path / "home"

    result = _seed(source, home)

    assert result.returncode == 0, result.stderr
    assert (home / "AGENTS.md").read_text(encoding="utf-8") == "shipped guide\n"


def test_seed_dry_run_says_the_guide_would_be_overwritten(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    source = root / "slife2.yaml"
    source.write_text("shipped: true\n", encoding="utf-8")
    (root / "AGENTS.md").write_text("shipped guide\n", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    (home / "AGENTS.md").write_text("old guide\n", encoding="utf-8")

    result = _seed(source, home, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "would overwrite" in result.stdout
    assert (home / "AGENTS.md").read_text(encoding="utf-8") == "old guide\n"


def test_seed_does_nothing_in_a_checkout(tmp_path: Path) -> None:
    home = tmp_path / "repo"
    home.mkdir()
    source = home / "slife2.yaml"
    source.write_text("shipped: true\n", encoding="utf-8")

    result = _seed(source, home)

    assert result.returncode == 0, result.stderr
    assert "checkout detected" in result.stdout
    assert not (home / "slife2-deprecated.yaml").exists()


def test_seed_dry_run_touches_nothing(tmp_path: Path) -> None:
    source = tmp_path / "repo" / "slife2.yaml"
    source.parent.mkdir()
    source.write_text("shipped: true\n", encoding="utf-8")
    home = tmp_path / "home"

    result = _seed(source, home, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "would create" in result.stdout
    assert not home.exists()


def test_readmes_document_the_installer() -> None:
    for name in ("README.md", "README.zh-CN.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "install.sh" in text, name
        assert "install.ps1" in text, name
        assert "slife2-deprecated.yaml" in text, name


def test_seed_copies_the_bundled_skills_and_jobs_over_the_home(
    tmp_path: Path,
) -> None:
    """**The same seed step, and the trees are overwritten.**  A bundled file
    replaces the home's copy of the same path; a file the home added under
    another name stays.  That is the whole update story — the bundle is the
    authority, not a versioned backup."""
    root = tmp_path / "repo"
    (root / "skills" / "one").mkdir(parents=True)
    (root / "skills" / "one" / "SKILL.md").write_text("bundled skill\n")
    (root / "jobs").mkdir()
    (root / "jobs" / "one.py").write_text("bundled job\n")
    source = root / "slife2.yaml"
    source.write_text("shipped: true\n", encoding="utf-8")

    home = tmp_path / "home"
    (home / "skills" / "one").mkdir(parents=True)
    (home / "skills" / "one" / "SKILL.md").write_text("old\n", encoding="utf-8")
    (home / "skills" / "one" / "mine.txt").write_text("keep\n", encoding="utf-8")
    (home / "jobs").mkdir()
    (home / "jobs" / "one.py").write_text("old\n", encoding="utf-8")
    (home / "jobs" / "mine.py").write_text("keep\n", encoding="utf-8")

    result = _seed(source, home)

    assert result.returncode == 0, result.stderr
    assert (home / "skills" / "one" / "SKILL.md").read_text(
        encoding="utf-8"
    ) == "bundled skill\n"
    assert (home / "skills" / "one" / "mine.txt").read_text(encoding="utf-8") == (
        "keep\n"
    )
    assert (home / "jobs" / "one.py").read_text(encoding="utf-8") == "bundled job\n"
    assert (home / "jobs" / "mine.py").read_text(encoding="utf-8") == "keep\n"
    assert "seeded" in result.stdout


def test_seed_dry_run_does_not_touch_the_trees(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "skills" / "one").mkdir(parents=True)
    (root / "skills" / "one" / "SKILL.md").write_text("bundled\n", encoding="utf-8")
    source = root / "slife2.yaml"
    source.write_text("shipped: true\n", encoding="utf-8")
    home = tmp_path / "home"
    (home / "skills" / "one").mkdir(parents=True)
    live = home / "skills" / "one" / "SKILL.md"
    live.write_text("old\n", encoding="utf-8")

    result = _seed(source, home, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert live.read_text(encoding="utf-8") == "old\n"
    assert "would copy" in result.stdout


def test_seed_trees_failure_is_a_warning_not_a_fatal_install(
    tmp_path: Path,
) -> None:
    """**A retryable content failure does not abort the install.**  The config
    and programs are in place; a locked skill or job is fixed by closing
    whatever holds it and running the installer again — so the seed says that
    and returns 0, rather than `die`-ing and leaving the user to search."""
    root = tmp_path / "repo"
    (root / "skills" / "one").mkdir(parents=True)
    (root / "skills" / "one" / "SKILL.md").write_text("bundled\n", encoding="utf-8")
    source = root / "slife2.yaml"
    source.write_text("shipped: true\n", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()

    # A file where the skills directory should go makes the copy fail.
    (home / "skills").write_text("not a directory\n", encoding="utf-8")

    result = _seed(source, home)

    assert result.returncode == 0, result.stderr
    assert "run the installer again" in result.stderr
    assert (home / "slife2.yaml").is_file(), "the config still landed"
    assert (home / "skills").read_text(encoding="utf-8") == "not a directory\n"
