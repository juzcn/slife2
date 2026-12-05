"""`slife2-file-tunnel`: the registry, the two tools, and the one public route.

Three halves, each driven where it can be reached without a real tunnel.

The *tools* run over the in-memory transport with a fake tunnel injected, so
what is under test is which file, which token and what the far end is told —
an injected provider makes that a contract rather than a patched module global.
The *public surface* is the share listener: a URL handed to a vision model is
worthless if `/share/<token>` does not answer, and dangerous if anything else
on the same hostname does.  The app is driven through ASGI for its answers,
and through a real loopback socket for the one property that matters — the
port the tunnel is given answers `/share/{token}` and nothing else.  The
*guards* — the credential denylist, the stat pin, the RFC 5987 filename — each
one was a bug before it was a test.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx2
import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

import slife2.helpers.timeouts as _T
from slife2.libs.host.config import FileTunnelSettings, load
from slife2.libs.host.paths import data_dir
from slife2.libs.plugin.audience import conversation_meta, for_the_model
from slife2.plugins.file_tunnel.providers import (
    _TUNNEL_URL_ENV,
    DEFAULT_PROVIDER,
    KNOWN_PROVIDERS,
    _TunnelProviderBase,
)
from slife2.plugins.file_tunnel.server import (
    Exposed,
    Exposure,
    Revoked,
    ShareListener,
    _ensure,
    build_server,
    content_disposition,
    is_credential_path,
    serve_exposed,
    share_app,
)

pytestmark = pytest.mark.unit

#: The checkout, found by the file that names it rather than by counting
#: directories up: a depth is a number that goes stale in silence.
REPO = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "pyproject.toml").is_file()
)


class FakeTunnel:
    """A tunnel that reports what a test tells it to, and records the calls.

    The tool half is about *addressing* — is there a URL, would it be served,
    what does the share URL look like — so a double that answers exactly those
    questions is what makes the assertions readable.
    """

    label = "fake"

    def __init__(
        self,
        *,
        url: str = "https://tunnel.test",
        active: bool = True,
        reachable: bool | None = True,
        can_start: bool = True,
        state: str | None = None,
        reason: str = "",
        vanishes: bool = False,
        inherited: bool = False,
    ) -> None:
        self.url = url
        self.active = active
        self.reachable = reachable
        self.can_start = can_start
        self.state = state
        self.reason = reason
        #: Reports a URL, then cannot build one — the tunnel dying between the
        #: reachability check and the call that hands the link over.
        self.vanishes = vanishes
        #: Whether the URL it reports is another process's (`SLIFE2_FILE_TUNNEL_URL`).
        self.inherited = inherited
        self.started: list[int] = []
        self.monitors: list[int] = []
        self.stops = 0
        self.edge_ip = ""
        self.edge_via_proxy = False
        self.binary_path = ""
        self.binary_source = ""

    @property
    def is_active(self) -> bool:
        return self.active

    @property
    def is_starting(self) -> bool:
        return False

    def reachability(self) -> bool | None:
        if self.reachable is None:
            return None
        return self.reachable and self.active

    def is_reachable(self) -> bool:
        value = self.reachability()
        return True if value is None else value

    def share_url_for(self, token: str) -> str | None:
        if self.vanishes:
            return None
        return f"{self.url}/share/{token}" if self.active else None

    def status(self) -> dict[str, str]:
        if self.state is not None:
            found: dict[str, str] = {"state": self.state, "url": ""}
            if self.reason:
                found["reason"] = self.reason
            return found
        if self.active:
            return {"state": "active", "url": self.url}
        return {"state": "idle", "url": ""}

    def start(self, port: int) -> str:
        self.started.append(port)
        if not self.can_start:
            raise RuntimeError("no tunnel today")
        self.active = True
        return self.url

    def stop(self) -> None:
        self.stops += 1
        self.active = False

    def start_monitor(self, port: int) -> None:
        self.monitors.append(port)

    def stop_monitor(self) -> None:
        return None


class SlowStartTunnel(FakeTunnel):
    """A tunnel whose eager start is still in flight when the first call lands.

    That is the ordinary case rather than a corner: the eager start is a task of
    its own (`build_server`'s lifespan), so a first tool call routinely arrives
    while it is running — and that window is the whole reason `_ensure` exists.
    """

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("active", False)
        super().__init__(**kwargs)
        self._in_flight = True

    @property
    def is_starting(self) -> bool:
        return self._in_flight

    def finish(self) -> None:
        """The eager start concludes: a URL published, no attempt in flight."""
        self._in_flight = False
        self.active = True


class NeverStarted(_TunnelProviderBase):
    """A provider whose monitor is the only thing that could start it."""

    label = "never"

    def __init__(self) -> None:
        super().__init__()
        self.started = 0

    def _do_start(self, port: int) -> str:
        self.started += 1
        return "https://second.test"

    def _teardown(self) -> None:
        return None

    def is_alive(self) -> bool:
        return True


@pytest.mark.asyncio
async def test_a_monitor_leaves_an_inherited_tunnel_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**An inherited URL is a tunnel this process did not start.**

    `SLIFE2_FILE_TUNNEL_URL` is another process handing down a tunnel that is
    already published; there is no child here to probe or respawn.  The monitor
    tested its own `_public_url` only, so a process with no tunnel of its own
    fell through to `start()` — minting a *second* tunnel and overwriting the
    variable the parent passed down, after which links minted here and there
    point at two different hostnames.
    """
    monkeypatch.setenv(_TUNNEL_URL_ENV, "https://inherited.test")
    monkeypatch.setattr(_T.timeouts.pacing, "tunnel_retry_delay", 0.01)
    monkeypatch.setattr(_T.timeouts.pacing, "tunnel_health", 0.01)
    provider = NeverStarted()
    provider.start_monitor(0)
    try:
        await asyncio.sleep(0.15)  # several passes of the monitor
    finally:
        provider.stop_monitor()
        await asyncio.sleep(0)

    assert provider.started == 0, "the monitor started a second tunnel"
    assert provider.public_url == "https://inherited.test"
    assert os.environ[_TUNNEL_URL_ENV] == "https://inherited.test", (
        "the inherited URL was overwritten"
    )


def server_for(tunnel: FakeTunnel | None = None) -> FastMCP:
    """The plugin over the default config, with one fake tunnel."""
    return build_server(load(), provider=tunnel or FakeTunnel())


async def ask(client: Client, tool: str, **arguments: Any) -> str:
    result = await client.call_tool(
        tool, arguments, meta=conversation_meta("jack"), raise_on_error=False
    )
    return "".join(getattr(block, "text", "") for block in result.content or [])


async def ask_json(client: Client, tool: str, **arguments: Any) -> dict[str, Any]:
    """One model-facing call, as the model reads it: the tool's JSON object.

    `result.data` is what FastMCP parsed out of the answer, so an assertion
    built on it is about the URL and the token rather than about the sentence
    that used to carry them.  `ask` stays for `tunnel_status`, which is nobody's
    tool and answers a JSON *document* as text — the two are read differently
    because they are two different things, and a reader that guessed which it
    held would be reading a shape rather than a fact.  A refusal raises
    `ToolError`, which the refusal tests assert.
    """
    result = await client.call_tool(tool, arguments, meta=conversation_meta("jack"))
    return result.data


async def fetch(app: Any, path: str) -> httpx2.Response:
    """One GET against the real ASGI app — no socket, no tunnel."""
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://t") as http:
        return await http.get(path)


async def fetch_live(port: int, path: str) -> httpx2.Response:
    """One GET against the loopback port the tunnel is pointed at."""
    async with httpx2.AsyncClient(base_url=f"http://127.0.0.1:{port}") as http:
        return await http.get(path)


def exposed_url(answer: dict[str, Any]) -> str:
    """The URL out of what `expose_local_file` answers."""
    url = answer["url"]
    assert isinstance(url, str)
    return url


# --- the surface --------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_home_with_a_different_tunnel_section_is_refused(
    tmp_path: Path,
) -> None:
    """**One tunnel per machine; a different section is refused, not ignored.**

    The provider and its options are chosen when the process starts.  A home
    that wrote a different `file-tunnel:` cannot be served by the same tunnel,
    and using the starter's silently would be the config leak this check
    exists to stop.
    """
    picture = tmp_path / "picture.png"
    picture.write_bytes(b"pixels")
    starter = load()
    theirs = replace(
        starter,
        file_tunnel=replace(
            starter.file_tunnel,
            active="cloudflare",
            providers={"cloudflare": {}},
        ),
    )
    server = build_server(starter, source=lambda: theirs, provider=FakeTunnel())

    async with Client(server) as client:
        answer = await ask(client, "expose_local_file", path=str(picture))

    assert "one tunnel per machine" in answer
    assert "cloudflare" in answer


@pytest.mark.asyncio
async def test_the_two_tools_are_the_models_and_the_third_is_not() -> None:
    """The plugins's own tools arrive by `tools/list`, and the audience mark is
    the only thing that decides which reach a model.  `tunnel_status` is the
    diagnosis the tunnel otherwise has no way to report, and it must never be
    something the model calls."""
    async with Client(server_for()) as client:
        listed = {tool.name: tool for tool in await client.list_tools()}

    assert set(listed) == {
        "expose_local_file",
        "unexpose_local_file",
        "tunnel_status",
    }
    assert for_the_model(listed["expose_local_file"].meta)
    assert for_the_model(listed["unexpose_local_file"].meta)
    assert not for_the_model(listed["tunnel_status"].meta)


@pytest.mark.asyncio
async def test_the_description_of_an_exposure_says_what_really_ends_it() -> None:
    """**The description is what the model reads, so it has to be true.**

    It promised the URL stops being served "if the file changes or when the
    conversation ends", and nothing implements the second half: the registry is
    process-lifetime and keyed by a token that no conversation owns, and only
    `unexpose_local_file` or the process exiting takes an entry out of it.  So
    a model told this leaves a public URL live for the rest of the run, believing
    the one thing that would have cleaned it up is the conversation ending — and
    the file it published is the sort of thing this guard list exists to keep in
    (`is_credential_path`).  The description says what happens, and names the
    tool that does what the model was told would happen by itself.
    """
    async with Client(server_for()) as client:
        listed = {tool.name: tool for tool in await client.list_tools()}

    description = listed["expose_local_file"].description or ""
    assert "when the conversation ends" not in description
    assert "slife2 is running" in description
    assert "unexpose_local_file" in description


# --- exposing -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_exposing_answers_with_a_public_url(tmp_path: Path) -> None:
    picture = tmp_path / "photo.png"
    picture.write_bytes(b"png-bytes")

    async with Client(server_for()) as client:
        answer = await ask_json(client, "expose_local_file", path=str(picture))

    assert answer["file"] == "photo.png"
    assert exposed_url(answer).startswith("https://tunnel.test/share/")
    # The token is the URL's last part and the key `unexpose_local_file` takes,
    # so it is answered as a field of its own rather than left to be cut out.
    assert answer["token"] == exposed_url(answer).rsplit("/", 1)[-1]
    assert len(answer["token"]) == 30


@pytest.mark.asyncio
async def test_an_inherited_url_refuses_to_expose(tmp_path: Path) -> None:
    """**A URL another process started is served by that process.**

    `SLIFE2_FILE_TUNNEL_URL` names a tunnel whose share listener is not this
    process's, and `Exposed` is per process: a token minted here is a link the
    far end answers 403 for.  The tool refuses rather than handing one out.
    """
    picture = tmp_path / "photo.png"
    picture.write_bytes(b"png-bytes")

    async with Client(server_for(FakeTunnel(inherited=True))) as client:
        with pytest.raises(ToolError, match="403"):
            await ask_json(client, "expose_local_file", path=str(picture))


@pytest.mark.asyncio
async def test_a_relative_path_is_the_models_working_directory() -> None:
    """**A relative path is the data directory's, not this daemon's.**

    The agent's tools run in the data directory, so a path one of them printed
    is relative to it — and that is what the tool tells a model.  The file
    tunnel's own process runs in `runtime/` (the directory this package calls
    reconstructible), so resolving a relative path there named a different
    file, or, as here, no file at all.
    """
    picture = data_dir() / "relative.png"
    picture.write_bytes(b"png-bytes")

    async with Client(server_for()) as client:
        answer = await ask_json(client, "expose_local_file", path="relative.png")

    assert answer["file"] == "relative.png"


@pytest.mark.asyncio
async def test_the_same_file_twice_is_the_same_link(tmp_path: Path) -> None:
    """A second call for an unchanged file hands back the link already out
    there — minting another would leave the first one serving the same bytes
    under a URL nobody was told about."""
    picture = tmp_path / "photo.png"
    picture.write_bytes(b"png-bytes")

    async with Client(server_for()) as client:
        first = await ask_json(client, "expose_local_file", path=str(picture))
        second = await ask_json(client, "expose_local_file", path=str(picture))

    assert exposed_url(first) == exposed_url(second)


@pytest.mark.asyncio
async def test_a_changed_file_gets_a_new_link(tmp_path: Path) -> None:
    """The pin is the point: re-exposing must not hand back the URL that now
    answers 403 to everyone holding it."""
    picture = tmp_path / "photo.png"
    picture.write_bytes(b"one")
    async with Client(server_for()) as client:
        first = await ask_json(client, "expose_local_file", path=str(picture))
        picture.write_bytes(b"two, and longer")
        second = await ask_json(client, "expose_local_file", path=str(picture))

    assert exposed_url(first) != exposed_url(second)


@pytest.mark.asyncio
async def test_a_missing_file_is_refused() -> None:
    async with Client(server_for()) as client:
        with pytest.raises(ToolError, match="no file at"):
            await client.call_tool(
                "expose_local_file",
                {"path": str(Path("nowhere") / "absent.png")},
                meta=conversation_meta("jack"),
            )


@pytest.mark.asyncio
async def test_a_directory_is_refused(tmp_path: Path) -> None:
    async with Client(server_for()) as client:
        with pytest.raises(ToolError, match="directory, not a file"):
            await client.call_tool(
                "expose_local_file",
                {"path": str(tmp_path)},
                meta=conversation_meta("jack"),
            )


@pytest.mark.asyncio
async def test_a_private_credential_is_refused(tmp_path: Path) -> None:
    """A share URL is public while the tunnel is up, so publishing a key is
    publishing it."""
    secret = tmp_path / "id_ed25519"
    secret.write_bytes(b"-----BEGIN OPENSSH PRIVATE KEY-----")

    async with Client(server_for()) as client:
        with pytest.raises(ToolError, match="private credential"):
            await client.call_tool(
                "expose_local_file",
                {"path": str(secret)},
                meta=conversation_meta("jack"),
            )


@pytest.mark.asyncio
async def test_a_dotenv_is_refused(tmp_path: Path) -> None:
    env = tmp_path / ".env.production"
    env.write_bytes(b"API_KEY=secret")

    async with Client(server_for()) as client:
        with pytest.raises(ToolError, match="private credential"):
            await client.call_tool(
                "expose_local_file", {"path": str(env)}, meta=conversation_meta("jack")
            )


@pytest.mark.asyncio
async def test_the_credential_guard_reads_the_path_that_will_be_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A harmless name must not launder the file it points at.

    `expose_local_file` registers and serves `str(target.resolve())`, so a
    symlink (`photo.png` → `~/.ssh/id_rsa`) sailed past a denylist check made
    on the name as given and handed the private key out under a share URL —
    exactly what the guard promises cannot happen.  The symlink is simulated by
    making `resolve()` answer with the credential (the files themselves are
    real) because creating one needs a privilege Windows does not grant by
    default, and *which path the guard reads* is the thing that was wrong.
    """
    secret = tmp_path / "id_rsa"
    secret.write_bytes(b"-----BEGIN OPENSSH PRIVATE KEY-----")
    decoy = tmp_path / "photo.png"
    decoy.write_bytes(b"png-bytes")

    real_resolve = Path.resolve

    def resolve(inner: Path, *args: Any, **kwargs: Any) -> Path:
        return real_resolve(secret) if inner == decoy else real_resolve(inner)

    monkeypatch.setattr(Path, "resolve", resolve)

    async with Client(server_for()) as client:
        with pytest.raises(ToolError, match="private credential"):
            await client.call_tool(
                "expose_local_file",
                {"path": str(decoy)},
                meta=conversation_meta("jack"),
            )


@pytest.mark.asyncio
async def test_no_tunnel_is_a_failure_not_a_link(tmp_path: Path) -> None:
    picture = tmp_path / "photo.png"
    picture.write_bytes(b"png-bytes")
    dead = FakeTunnel(active=False, can_start=False)

    async with Client(server_for(dead)) as client:
        with pytest.raises(ToolError, match="not up"):
            await client.call_tool(
                "expose_local_file",
                {"path": str(picture)},
                meta=conversation_meta("jack"),
            )


@pytest.mark.asyncio
async def test_an_unreachable_tunnel_refuses_instead_of_handing_out_a_link(
    tmp_path: Path,
) -> None:
    """A published URL is not a working one.  A transport that lost the edge
    keeps its URL and answers every request to it with HTTP 530, so handing it
    out is handing out a dead link — and the caller finds out later, from a
    model that could not fetch the file."""
    picture = tmp_path / "photo.png"
    picture.write_bytes(b"png-bytes")
    flapping = FakeTunnel(reachable=False)

    async with Client(server_for(flapping)) as client:
        with pytest.raises(ToolError, match="530"):
            await client.call_tool(
                "expose_local_file",
                {"path": str(picture)},
                meta=conversation_meta("jack"),
            )


@pytest.mark.asyncio
async def test_a_tunnel_that_died_mid_call_is_a_failure(tmp_path: Path) -> None:
    picture = tmp_path / "photo.png"
    picture.write_bytes(b"png-bytes")

    async with Client(server_for(FakeTunnel(vanishes=True))) as client:
        with pytest.raises(ToolError, match="went away"):
            await client.call_tool(
                "expose_local_file",
                {"path": str(picture)},
                meta=conversation_meta("jack"),
            )


# --- withdrawing --------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_unexposing_stops_the_link(tmp_path: Path) -> None:
    picture = tmp_path / "photo.png"
    picture.write_bytes(b"png-bytes")
    tunnel = FakeTunnel(active=False)
    server = build_server(load(), provider=tunnel)

    async with Client(server) as client:
        token = (await ask_json(client, "expose_local_file", path=str(picture)))[
            "token"
        ]
        # The tunnel's target is the share listener, so this is the URL a
        # remote fetcher would reach — the same bytes, one hop of loopback.
        port = tunnel.started[-1]
        assert (await fetch_live(port, f"/share/{token}")).status_code == 200

        # A whole share URL works as well as the token, and the answer names the
        # token it actually withdrew rather than what it was handed.
        answer = await ask_json(
            client, "unexpose_local_file", token=f"https://x/share/{token}"
        )
        assert answer == {"token": token}

        assert (await fetch_live(port, f"/share/{token}")).status_code == 403


@pytest.mark.asyncio
async def test_unexposing_something_unknown_is_refused() -> None:
    async with Client(server_for()) as client:
        with pytest.raises(ToolError, match="no link with the token"):
            await client.call_tool(
                "unexpose_local_file",
                {"token": "deadbeef"},
                meta=conversation_meta("jack"),
            )


@pytest.mark.asyncio
async def test_an_empty_token_is_refused() -> None:
    async with Client(server_for()) as client:
        with pytest.raises(ToolError, match="no token was given"):
            await client.call_tool(
                "unexpose_local_file", {"token": "  "}, meta=conversation_meta("jack")
            )


@pytest.mark.asyncio
async def test_one_conversation_cannot_revoke_anothers_link(tmp_path: Path) -> None:
    """The tokens live in one map, because `GET /share/<token>` carries no
    identity — so without this rule any agent could kill any other's link."""
    picture = tmp_path / "photo.png"
    picture.write_bytes(b"png-bytes")
    server = server_for()

    async with Client(server) as client:
        token = (await ask_json(client, "expose_local_file", path=str(picture)))[
            "token"
        ]
        result = await client.call_tool(
            "unexpose_local_file",
            {"token": token},
            meta=conversation_meta("someone-else"),
            raise_on_error=False,
        )
    assert "another conversation" in "".join(
        getattr(block, "text", "") for block in result.content or []
    )


# --- the tunnel's own report --------------------------------------------------


@pytest.mark.asyncio
async def test_status_says_what_the_tunnel_is_doing() -> None:
    async with Client(server_for()) as client:
        reported = await ask(client, "tunnel_status")

    assert '"state": "active"' in reported
    assert '"reachable": true' in reported
    assert '"provider": "ngrok"' in reported


@pytest.mark.asyncio
async def test_status_names_the_program_that_actually_ran() -> None:
    """A CLI provider resolves its binary on PATH, so the provider name alone
    does not say which program is running.  `tunnel_status` reads the resolved
    `binary_path` — the same way it reads `edge_ip` — and reports it, so the
    path is readable from the one tool that reports the tunnel's live facts.
    """
    tunnel = FakeTunnel()
    tunnel.binary_path = "/opt/cf/cloudflared"

    async with Client(server_for(tunnel)) as client:
        reported = await ask(client, "tunnel_status")

    assert '"binary": "/opt/cf/cloudflared"' in reported


@pytest.mark.asyncio
async def test_status_reports_the_edge_and_the_binary_source() -> None:
    """**The facts are the provider's own**, read directly from the contract.

    `edge_ip`, `edge_via_proxy` and `binary_source` were probed with `getattr`
    so a double missing one reported "not observed"; every provider has them,
    and a missing one is now an error rather than a quieter answer.
    """
    tunnel = FakeTunnel()
    tunnel.edge_ip = "203.0.113.7"
    tunnel.edge_via_proxy = True
    tunnel.binary_source = "path"

    async with Client(server_for(tunnel)) as client:
        reported = await ask(client, "tunnel_status")

    assert '"edge_ip": "203.0.113.7"' in reported
    assert '"edge_via_proxy": true' in reported
    assert '"binary_source": "path"' in reported


@pytest.mark.asyncio
async def test_reachable_is_reported_apart_from_active() -> None:
    """'A URL exists' and 'that URL would be served' are different facts, and a
    reader that conflates them reads an outage as healthy."""
    async with Client(server_for(FakeTunnel(reachable=False))) as client:
        reported = await ask(client, "tunnel_status")

    assert '"state": "active"' in reported
    assert '"reachable": false' in reported


@pytest.mark.asyncio
async def test_a_probe_that_cannot_answer_is_unknown_not_reachable(
    tmp_path: Path,
) -> None:
    """**A broken probe is not a working URL.**

    The safe decision is kept — unknown does not tear the tunnel down — but the
    fact is reported as `null` and `probe: failed`, and an exposure carries the
    caveat rather than a health claim the probe did not make.
    """
    picture = tmp_path / "photo.png"
    picture.write_bytes(b"png-bytes")
    unknown = FakeTunnel(reachable=None)

    async with Client(server_for(unknown)) as client:
        reported = await ask(client, "tunnel_status")
        exposed = await ask_json(client, "expose_local_file", path=str(picture))

    assert '"reachable": null' in reported
    assert '"probe": "failed"' in reported
    assert exposed["reachability"].startswith("the tunnel's liveness probe")


@pytest.mark.asyncio
async def test_a_failed_tunnel_reports_its_reason() -> None:
    failed = FakeTunnel(active=False, can_start=False, state="failed", reason="boom")
    async with Client(server_for(failed)) as client:
        reported = await ask(client, "tunnel_status")

    assert '"state": "failed"' in reported
    assert '"reason": "boom"' in reported
    assert '"reachable": false' in reported


@pytest.mark.asyncio
async def test_status_counts_what_is_exposed(tmp_path: Path) -> None:
    picture = tmp_path / "photo.png"
    picture.write_bytes(b"png-bytes")
    async with Client(server_for()) as client:
        assert '"exposed": 0' in await ask(client, "tunnel_status")
        await ask(client, "expose_local_file", path=str(picture))
        assert '"exposed": 1' in await ask(client, "tunnel_status")


# --- the start the first call depends on ---------------------------------------


@pytest.mark.asyncio
async def test_a_call_during_an_in_flight_start_waits_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_ensure` exists for the seconds between the plugin being ready and the
    tunnel being established — which is exactly an in-flight eager start.

    Returning early there (its old shape) made the function contradict its own
    docstring: the first call was told "the tunnel is not up" for an attempt
    that was two seconds from answering.
    """
    monkeypatch.setattr(_T.timeouts.pacing, "tunnel_retry_delay", 0.01)
    tunnel = SlowStartTunnel()

    async def finish_soon() -> None:
        await asyncio.sleep(0.05)
        tunnel.finish()

    finisher = asyncio.create_task(finish_soon())
    await _ensure(tunnel, 24038)

    # The wait is the fix: with the old early return, `_ensure` comes back
    # before the finisher runs and this is still False.
    assert tunnel.is_active is True
    # The in-flight attempt was the answer: no second start was attempted on
    # top of it (the provider would have refused one as "already in progress").
    assert tunnel.started == []
    await finisher


@pytest.mark.asyncio
async def test_a_start_that_outlives_its_budget_is_left_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A start that never concludes must end as an honest "not up" rather than
    a call that never returns, and must not race a second attempt at the
    provider — which the single-flight guard would refuse anyway."""
    monkeypatch.setattr(_T.timeouts.pacing, "tunnel_retry_delay", 0.01)
    monkeypatch.setattr(_T.timeouts.ready, "tunnel_start", 0.05)
    tunnel = SlowStartTunnel()  # never finishes

    await _ensure(tunnel, 24038)  # must return, not hang

    assert tunnel.is_active is False
    assert tunnel.started == []


# --- the route, through the real app ------------------------------------------


@pytest.mark.asyncio
async def test_an_unknown_token_is_403() -> None:
    response = await fetch(share_app(Exposed()), "/share/deadbeef")
    assert response.status_code == 403


@pytest.mark.integration
@pytest.mark.asyncio
async def test_the_share_listener_answers_one_route_and_nothing_else(
    tmp_path: Path,
) -> None:
    """**The security property, at the listener.**  A tunnel forwards a port,
    so the public surface is whatever that port answers.  This one answers the
    share route and refuses every other path — in particular the MCP endpoint
    that shares the process and the hostname's would-be port.
    """
    payload = b"file-content-bytes"
    picture = tmp_path / "data.bin"
    picture.write_bytes(payload)
    exposed = Exposed()
    exposure = exposed.register(str(picture), None)
    listener = ShareListener(share_app(exposed))
    port = await listener.start()
    try:
        served = await fetch_live(port, f"/share/{exposure.token}")
        assert served.status_code == 200
        assert served.content == payload
        assert served.headers["Content-Type"].startswith("application/octet-stream")
        assert served.headers["Content-Length"] == str(len(payload))
        assert served.headers["Content-Disposition"] == 'inline; filename="data.bin"'

        assert (await fetch_live(port, "/mcp")).status_code == 404
        assert (await fetch_live(port, "/")).status_code == 404
        # The route exists but has no POST; Starlette answers 405, not 404.
        async with httpx2.AsyncClient(base_url=f"http://127.0.0.1:{port}") as http:
            assert (await http.post(f"/share/{exposure.token}")).status_code == 405
    finally:
        await listener.stop()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_the_tunnel_is_pointed_at_the_share_listener(tmp_path: Path) -> None:
    """The whole feature, and the boundary, in one test: a tool call, a token,
    the bytes a third party gets from the port the tunnel was actually given —
    and a 404 for the MCP endpoint on that same port.

    The port comes from the injected tunnel rather than from the config,
    because that is the claim: the tunnel is handed the listener's address,
    not the MCP server's.
    """
    payload = b"file-content-bytes"
    picture = tmp_path / "data.bin"
    picture.write_bytes(payload)
    tunnel = FakeTunnel(active=False)
    server = build_server(load(), provider=tunnel)

    async with Client(server) as client:
        answer = await ask_json(client, "expose_local_file", path=str(picture))
        port = tunnel.started[-1]
        served = await fetch_live(port, f"/share/{answer['token']}")
        mcp = await fetch_live(port, "/mcp")

    assert served.status_code == 200
    assert served.content == payload
    assert mcp.status_code == 404, "the MCP endpoint is on the public port"


@pytest.mark.asyncio
async def test_a_deleted_file_is_404(tmp_path: Path) -> None:
    picture = tmp_path / "gone.png"
    picture.write_bytes(b"x")
    exposure = Exposure("t" * 30, str(picture), None)
    picture.unlink()
    assert (await serve_exposed(exposure)).status_code == 404


@pytest.mark.asyncio
async def test_a_replaced_file_is_refused(tmp_path: Path) -> None:
    """The pin: a path swapped after the link was made must not serve the new
    content to everyone holding the old one."""
    picture = tmp_path / "data.txt"
    picture.write_bytes(b"original")
    exposure = Exposure("t" * 30, str(picture), None)
    picture.write_bytes(b"replaced, and longer than before")
    assert (await serve_exposed(exposure)).status_code == 403


@pytest.mark.asyncio
async def test_a_file_replaced_after_the_check_streams_the_pinned_bytes(
    tmp_path: Path,
) -> None:
    """**The pin, the length and the bytes are one observation of the file.**

    A `stat` followed by a lazy `open` is two looks at a path a writer can
    change in between: the response was built from the pinned file's size and
    then streamed whatever the path held at iteration, so a replaced file was
    served despite its pin (and a longer one overran the length).  The handle is
    opened first and the body comes from it.
    """
    picture = tmp_path / "data.txt"
    picture.write_bytes(b"the pinned bytes")
    exposure = Exposure("t" * 30, str(picture), None)

    response = await serve_exposed(exposure)
    assert response.status_code == 200
    # The writer rotates the file after the response has been decided: a new
    # file renamed over the path.  On Windows the open handle refuses the
    # rename; on POSIX the handle keeps the inode the pin was taken from.
    replacement = tmp_path / "replacement.txt"
    replacement.write_bytes(b"new bytes written after the check, and longer")
    try:
        os.replace(replacement, picture)
    except PermissionError:
        pass  # the open handle is why; the pinned bytes are still readable

    body = b"".join([chunk async for chunk in response.body_iterator])
    assert body == b"the pinned bytes"
    assert response.headers["Content-Length"] == str(len(b"the pinned bytes"))


@pytest.mark.asyncio
async def test_a_non_latin_filename_does_not_break_the_header(tmp_path: Path) -> None:
    """HTTP headers are Latin-1.  A CJK filename used to raise
    `UnicodeEncodeError` inside Starlette while writing the header — a 500 for
    a file whose only sin was its name."""
    payload = b"\xe4\xb8\xad\xe6\x96\x87"
    picture = tmp_path / "报告.pdf"
    picture.write_bytes(payload)
    exposure = Exposure("t" * 30, str(picture), None)

    response = await serve_exposed(exposure)
    assert response.status_code == 200
    disposition = response.headers["Content-Disposition"]
    assert "filename*=UTF-8''" in disposition
    assert "%E6%8A%A5%E5%91%8A.pdf" in disposition
    assert b"".join([chunk async for chunk in response.body_iterator]) == payload


# --- the guards, as units -----------------------------------------------------


@pytest.mark.parametrize(
    "name, expected",
    [
        ("photo.png", 'inline; filename="photo.png"'),
        ('od"d.png', 'inline; filename="od_d.png"'),
    ],
)
def test_content_disposition_for_a_latin1_name(name: str, expected: str) -> None:
    assert content_disposition(name) == expected


def test_content_disposition_carries_a_non_latin_name_twice() -> None:
    disposition = content_disposition("报告.pdf")
    assert 'filename="' in disposition  # an ASCII fallback for old clients
    assert "filename*=UTF-8''" in disposition  # the real name, per RFC 5987


@pytest.mark.parametrize(
    "path, refused",
    [
        (".env", True),
        (".env.local", True),
        ("keys/id_rsa", True),
        ("id_ed25519", True),
        ("sub/dir/.npmrc", True),
        ("photo.png", False),
        ("environment.py", False),  # not a `.env` just because it starts so
        ("report.pdf", False),
    ],
)
def test_which_paths_look_like_credentials(path: str, refused: bool) -> None:
    assert is_credential_path(Path(path)) is refused


# --- the registry -------------------------------------------------------------


def test_a_token_is_30_hex_characters() -> None:
    """Deliberately under 32: that is the length a generic redactor treats as a
    secret, and a share link is one that has to survive being written down."""
    exposure = Exposed().register("/some/file.txt", None)
    assert len(exposure.token) == 30
    assert all(character in "0123456789abcdef" for character in exposure.token)


def test_a_token_is_the_whole_capability(tmp_path: Path) -> None:
    """A call that names no conversation still gets a link — the route that
    serves it never sees who is asking, so the token is what protects it."""
    picture = tmp_path / "a.png"
    picture.write_bytes(b"x")
    exposed = Exposed()
    exposure = exposed.register(str(picture), None)
    assert exposed.lookup(exposure.token) is exposure
    # ...and an unowned link is anyone's to withdraw.
    assert exposed.revoke(exposure.token, ("jack", "")) is Revoked.OK
    assert exposed.lookup(exposure.token) is None


def test_distinct_files_get_distinct_tokens(tmp_path: Path) -> None:
    one, two = tmp_path / "a.png", tmp_path / "b.png"
    one.write_bytes(b"a")
    two.write_bytes(b"b")
    exposed = Exposed()
    assert (
        exposed.register(str(one), None).token != exposed.register(str(two), None).token
    )


def test_one_file_exposed_by_two_conversations_is_two_links(tmp_path: Path) -> None:
    """**A token belongs to the conversation that minted it.**

    Reuse used to be keyed by the path alone, so a second conversation exposing
    one file was handed the first's token: it could not revoke its own link,
    and the first conversation's revoke killed the second's.  The same owner
    re-exposing an unchanged file still gets its token back — that is the reuse
    this registry is for.
    """
    picture = tmp_path / "a.png"
    picture.write_bytes(b"x")
    exposed = Exposed()
    first = exposed.register(str(picture), ("jack", ""))
    second = exposed.register(str(picture), ("jill", ""))

    assert first.token != second.token
    assert exposed.register(str(picture), ("jack", "")).token == first.token

    assert exposed.revoke(first.token, ("jill", "")) is Revoked.FOREIGN
    assert exposed.revoke(first.token, ("jack", "")) is Revoked.OK
    assert exposed.lookup(second.token) is second, "the other conversation's link"
    assert exposed.revoke(second.token, ("jill", "")) is Revoked.OK


def test_an_unknown_token_looks_up_to_nothing() -> None:
    assert Exposed().lookup("deadbeef") is None


def test_a_file_deleted_between_the_check_and_the_register(tmp_path: Path) -> None:
    """Every check-then-act has that window, and it has to close as a sentence
    rather than a traceback: `expose_local_file` proves the file exists and
    then registers it, and the file may be gone by the second step.

    **And the dead link goes with it.**  Re-registering a path whose pin no
    longer matches mints a new token and retires the old one, which is the half
    that matters here: the first URL addresses a file that is gone (it answers
    404, `serve_exposed`), so handing it back — or leaving it in the registry
    for whoever holds it — is a link nobody can use under a token the caller was
    told works.  What the old assertion checked was `Exposure.matches(None)`,
    which answers False on its own first line and cannot fail.
    """
    picture = tmp_path / "gone.png"
    picture.write_bytes(b"x")
    exposed = Exposed()
    first = exposed.register(str(picture), None)
    picture.unlink()

    again = exposed.register(str(picture), None)  # must not raise

    assert again.token and again.token != first.token, "the dead link was handed back"
    assert exposed.lookup(first.token) is None, (
        "a link to the deleted file still serves"
    )
    assert exposed.lookup(again.token) is again


@pytest.mark.asyncio
async def test_a_link_minted_while_the_file_was_absent_never_serves(
    tmp_path: Path,
) -> None:
    """The pin is what makes a link safe, so a link with no pin must refuse.

    `Exposure.__init__` swallows the `OSError` when the file is missing for the
    moment `register` looks, and `expose_local_file` checked a moment before —
    so registering anyway is the honest reading.  What that used to leave was an
    exposure whose `matches()` answered True to *anything* ("nothing was
    pinned, so nothing can have changed"), so bytes written at the path
    afterwards were served under a token already handed out.  With no baseline
    there is nothing to compare, so the unpinned link is refused instead.
    """
    ghost = tmp_path / "ghost.bin"
    exposure = Exposed().register(str(ghost), None)  # absent → nothing to pin
    assert exposure.ino is None

    ghost.write_bytes(b"bytes that appeared after the link was made")
    assert (await serve_exposed(exposure)).status_code == 403


def test_the_config_the_shipped_file_names_is_one_this_build_builds() -> None:
    """`slife2.yaml` is what every install seeds, so a provider it ships that
    this build cannot construct is a tunnel that fails on first run.

    Reads the real file, whose `${VAR}` references stay unresolved until
    `options_for` runs when a tunnel starts — the load no longer opens
    credstore in every server process.  A shipped config that only parses on
    the machine it was written on is the bug this catches.
    """
    root = REPO
    section = load(root / "slife2.yaml").file_tunnel
    assert section.active in KNOWN_PROVIDERS
    for name in KNOWN_PROVIDERS:
        assert name in section.providers, f"{name} missing from slife2.yaml"


def test_the_default_active_provider_is_the_module_constant() -> None:
    """Spelled out in `slife2/libs/host/config.py` rather than imported, by the rule that
    keeps the TUI and the agent loop from pulling in a tunnel's SDK — so the two
    ends of that fact are pinned here."""
    assert FileTunnelSettings().active == DEFAULT_PROVIDER


def test_the_shipped_config_reaches_the_plugin() -> None:
    """The section, the `servers:` entry and the plugin's own key have to agree
    or the plugin starts with no address to forward to."""
    root = REPO
    config = load(root / "slife2.yaml")
    assert config.server("file-tunnel").port == 24038
    assert "file-tunnel" in config.plugins()


@pytest.mark.asyncio
async def test_the_lifespan_does_not_start_over_an_inherited_tunnel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The eager attempt ran before `inherited` was ever consulted.**  A
    process handed a live tunnel by `SLIFE2_FILE_TUNNEL_URL` started a second
    one on load, overwrote the variable, and from then on handed out links the
    parent's listener did not serve."""
    monkeypatch.setenv(_TUNNEL_URL_ENV, "https://inherited.test")
    provider = FakeTunnel(inherited=True, url="https://inherited.test")

    async with Client(server_for(provider)):
        pass

    assert provider.started == [], "the lifespan minted a second tunnel"
    assert os.environ[_TUNNEL_URL_ENV] == "https://inherited.test"


def test_the_live_token_is_not_written_to_the_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """**The token is the whole capability**, and its 30 hex characters are
    deliberately under what a generic redactor masks.  The debug line therefore
    wrote a live share URL capability into a log `slife2 logs` shows."""
    import logging

    from slife2.plugins.file_tunnel.server import Exposed

    path = tmp_path / "private.txt"
    path.write_text("not for everybody", encoding="utf-8")
    exposed = Exposed()

    with caplog.at_level(logging.DEBUG, logger="slife2.plugins.file_tunnel.server"):
        exposure = exposed.register(str(path), None)

    assert exposure.token not in caplog.text
