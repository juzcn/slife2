"""Shared test setup.

Four autouse fixtures, each guarding something every test would otherwise have
to remember, and the first is the difference between a test suite and a loaded
gun: **every test runs against its own data directory.**

The reason is the last act of `slife2.main`.  When the last client exits it stops
the shared MCP servers, and "the last client" is decided by pid liveness against
whatever data directory is in force.  A test that reaches that path with the
default data directory therefore stops a developer's real daemons — and under a
checkout `data_dir()` resolves to *the checkout itself*, so the default is
exactly the directory they are running against.  The symptom is a server that
keeps disappearing rather than a failing test, which is the worst way for it to
show up.

Autouse, and here rather than in the two modules that first needed it, because
the tests it protects are the ones that never mention the data directory — and
because a hazard guarded in two files out of eight is a hazard that comes back
the next time somebody adds a file.  `test_smoke.py` already calls `main()`
directly from a module that had no such guard.

The second is about a dependency rather than a directory, and it is here for the
same reason: the token estimator will fetch a few megabytes of vocabulary over
the network the first time it is asked for one, and a suite that claims to need
no network must not acquire one because a test happened to size a turn.  Its
docstring below says what it pins and how a test opts back in.

The third is **the same gun as the first, pointed at the addresses**.  The two
that guard a directory cover `/agents`; nothing covered the ports, and a port is
what a hand-over needs.
"""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from slife2.libs.host import secrets
from slife2.libs.host.paths import MACHINE_ENV_VAR
from slife2.libs.turn import tokens

#: Every module that dials one of *our* servers, and the names it does it
#: through.  Named as strings because importing the plugin stack — `fastmcp`,
#: the loop, the model clients — is not something a conftest should make every
#: worker do at collection time; the fixture resolves them on first use.
#:
#: The list is the whole guard, so it is worth saying what each dial reaches:
#:
#:   * `handover` — the window, and one road only: a delivery that finds no
#:     window is a hard failure.  A subagent's road is not this module's — it is
#:     the a2a plugin's own, and it is the second entry added below.
#:   * `launcher` — two dials, and both reach a home: the readiness probe
#:     `ensure` waits on, and `open_catalogue`'s ask that makes a home's
#:     `agents/tools.db` exist.  The second writes a file, but the file it makes
#:     is *a home's*, so a test that reached a live hub would build a live
#:     directory's catalogue out of a `tmp_path` config — and would leave a real
#:     `tools.db` behind for the next run to find.  `test_a_turn_over_the_real_stack`
#:     asks for this one back (`real_dialer`): the servers its launcher probes
#:     are its own, started on ports it picked.
#:   * `turn.runtime` — the hub, the context store and the model for a turn,
#:     for the agent server and the agent-task server alike.  A forgotten
#:     `backend=` or client is a live, paid call.
#:   * `schedule_server` — the agent-task plugin it dispatches a run to.
#:   * `agent.core` / `agent.membership` — the cabinet and the subagent
#:     network, the peers a turn of the agent's own reaches directly; the leak
#:     that would *write* to a developer's real conversation goes through the
#:     runtime.
#:   * `context_server` — the model its decision needs to choose a context.
#:   * `llm.client` — `open_backend`, which is how anything above reaches a
#:     model server at all.
#:   * `embedder` — the embeddings endpoint, the other paid address.
#:
#: `slife2.tui.client` is deliberately **not** here: that one is how a test
#: reaches a server it started itself on an ephemeral port (`test_a2a`,
#: `test_tui_control`), and refusing it would take away the only way to exercise
#: a stream end to end.
_DIALERS: dict[str, tuple[str, ...]] = {
    "slife2.libs.harness.handover": ("open_server",),
    "slife2.libs.host.launcher": ("open_server",),
    "slife2.libs.turn.runtime": ("open_server", "open_backend"),
    "slife2.plugins.schedule.server": ("open_server",),
    "slife2.plugins.agent.server": ("open_server",),
    "slife2.plugins.agent.core": ("open_server",),
    "slife2.plugins.agent.membership": ("open_server",),
    "slife2.plugins.context.server": ("open_server",),
    "slife2.plugins.wechat.server": ("open_server",),
    "slife2.clients.model": ("open_server",),
    "slife2.clients.embedder": ("open_server",),
    # The a2a plugin, which dials for one thing only: a subagent's turn.  A
    # subagent has no window, so a message to it is run as a turn on the agent
    # server (`slife2.plugins.a2a.server.run_turn`) — a live, paid model call
    # from a test that forgot `agent_client=`, which is exactly the leak this
    # list exists to make loud.
    "slife2.plugins.a2a.server": ("open_server",),
}


@pytest.fixture(autouse=True)
def no_live_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    """Put this machine's running slife2 out of every test's reach.

    **A config's addresses are the machine's, and a test's are nobody's.**  The
    data-directory guard above stops a test from stopping real daemons; this one
    stops it from *talking* to them, which is worse because it cannot be told
    apart from success.  A plugin takes its peers as arguments —
    `window_client`, `hub_client`, `context_client`,
    `backend`, `tasks_client` — and `None` means "the real address in the
    config", which in a test is the developer's stack listening on the standard
    ports.  So a test that forgot one does not fail: it types into a live
    conversation, or hands a live conversation a trigger for a task whose ledger
    is in a `tmp_path` the live process has never heard of.

    That is not hypothetical.  It is what a full run of this suite did to a
    running `jack`: a `daily` schedule set in `test_schedule.py` came due against
    the real clock and was handed to the real window, which ran a turn asking
    about a task its own ledger has never held — and every `test_agent_task.py`
    answer whose test passed no `window=` arrived in the same conversation, one
    per test, each one naming a task in a registry only the test process has.
    The model on the other end spent a turn on each, correctly reporting that
    none of it was its own.

    **`open_server` is the seam because every one of those dials goes through
    it**, and patching it in the *dialling module* is what this codebase already
    does when a test wants to say what a peer answered (`test_wechat`,
    `test_runtime`, `test_server`).  A test that wants a real one still gets it by
    patching the name itself — its `monkeypatch` is this same object and undoes
    first — and a test that merely *left a peer out* now fails with the sentence
    that names what to pass instead, which is the whole point: the leak is loud
    rather than silent.
    """

    def refuse(url: str, *args: Any, **kwargs: Any) -> Any:
        """Stand in for the connection, and say which peer was left out.

        The arguments are only read to name it — every dialler passes a
        different pair (`name=` for a plugin, `server_name=` and a model for a
        backend) — because the sentence is a diagnosis, and "hand over the
        window" is worth more than "hand over the peer".
        """
        left_out = ", ".join(
            str(part)
            for part in (kwargs.get("name"), kwargs.get("server_name"), *args)
            if part
        )
        raise RuntimeError(
            f"a test tried to open a real connection to {url}"
            + (f" ({left_out})" if left_out else "")
            + ". This machine's slife2 may be running, and a test that reaches it "
            "types into a live conversation. Hand the plugin the peer instead: "
            "`window_client=`, `hub_client=`, `context_client=`, "
            "`backend=`, `tasks_client=`, `agent_client=`, `mesh_client=` — or patch "
            "this name in "
            "the module under "
            "test if the connection is the thing being tested."
        )

    for name, attributes in _DIALERS.items():
        module = importlib.import_module(name)
        for attribute in attributes:
            if hasattr(module, attribute):
                monkeypatch.setattr(module, attribute, refuse)


@pytest.fixture
def real_dialer(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], None]:
    """Put a real `open_server` back in one module, and say so at the call site.

    **The escape `no_live_stack` promises, made askable.**  Two tests are *about*
    the dial rather than tripped up by it — one probes a port nothing is
    listening on to assert the sentence `open_server` writes for that, and one
    proves a dispatch that cannot reach its peer still closes the run — and both
    would pass with the refusal in place while testing nothing they claim to.
    Handing them the real function is the same move `real_tokenizer` makes for
    the vocabulary, and it is deliberately a *fixture* rather than each test
    patching the name itself: reaching for the original means importing where the
    original lives, and a test that has to know that is a test that has stopped
    being about its own subject.
    """

    def restore(module: str) -> None:
        real = importlib.import_module("slife2.libs.plugin.protocol").open_server
        monkeypatch.setattr(importlib.import_module(module), "open_server", real)

    return restore


#: The real resolver, captured before anything patches it.  `monkeypatch`
#: replaces the module *attribute*, so holding the function object is what lets
#: `real_tokenizer` put it back.
_REAL_RESOLVER = tokens._openai_encoding


@pytest.fixture(autouse=True)
def isolated_runtime(tmp_path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point every test at its own data directory — **and its own runtime**.

    Two roots, because they are two kinds of fact (`slife2.libs.host.paths`): the
    data directory is the home a test works in, and the runtime directory is
    where the *machine's* daemons record themselves.  The second one defaults to
    `~/.slife2/runtime`, which on a developer's machine is a directory their own
    running stack is using — so a suite that did not redirect it would write
    records, claims and locks into the real one, and a test that passed here
    would be one that fails on a machine with nothing running.

    **And the home is given the files it requires** — its `slife2.yaml`, without
    which a home is refused at load (`load`, SDD §4.1), and its `AGENTS.md`,
    without which it is refused when the first system prompt is rendered.  A
    test that is about either refusal removes the file; every other test reads
    a home the same way a running slife2 does.
    """
    data = tmp_path / "data"
    monkeypatch.setenv("SLIFE2_DATA_DIR", str(data))
    monkeypatch.setenv("SLIFE2_RUNTIME_DIR", str(tmp_path / "runtime"))
    # The machine config is one file per machine, and the developer's is not
    # this test's: point every test at its own, whether or not it writes one.
    monkeypatch.setenv(MACHINE_ENV_VAR, str(tmp_path / "machine.yaml"))
    # `providers:` is the one section a file cannot leave out, so the shared
    # `A_HOME_CONFIG` supplies it and nothing else; every other section keeps
    # the built-in default the suite has always run on.
    from tests.fakes import home_config

    data.mkdir(parents=True, exist_ok=True)
    home_config(data)
    # The platform rule shifts ports on WSL in mirrored mode; a test asserts the
    # config it names, not the networking mode of the machine it runs on.
    import slife2.libs.host.config as config_module

    monkeypatch.setattr(config_module, "_wsl_mirrored", lambda: False)
    return data


@pytest.fixture(autouse=True)
def clean_registered_secrets():
    """**The masking registry is per process, and the suite is one process.**

    A test that resolves a credential registers it for masking; without this the
    next test's log or tool output could be masked by a value it never saw.  The
    registry is emptied around every test, so each one starts from the same
    state a fresh server process would.
    """
    secrets.reset()
    yield
    secrets.reset()


#: The deterministic stand-in the suite uses for the vocabulary: the old script
#: measure, kept here rather than in production.  Its numbers are what every
#: other test was written against, so pinning it keeps those tests about their
#: own subject; a test that is about the tokenizer asks for `real_tokenizer`.
_FAKE_NON_ASCII = re.compile("[^\x00-\x7f]")


def _fake_measure(text: str) -> int:
    _ascii_only, non_ascii = _FAKE_NON_ASCII.subn("", text)
    return non_ascii + (len(text) - non_ascii + 3) // 4


class _FakeEncoding:
    """What `_openai_encoding` answers in the suite: a cheap deterministic BPE."""

    def encode_ordinary(self, text: str) -> list[int]:
        return [0] * _fake_measure(text)


@pytest.fixture(autouse=True)
def no_tokenizer_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the suite off the real vocabulary: no parse per worker.

    `slife2.libs.turn.tokens` sizes a conversation with `tiktoken`'s `o200k_base`
    when it can read the bundled vocabulary, and reading it is a few megabytes
    parsed per *process* — under `-n auto`, once per worker, for a question most
    tests never ask.  The resolver is pinned to a deterministic fake with the
    old script measure's numbers, so every test that sizes a turn stays on the
    numbers it was written against.  `tests/libs/turn/test_tokens.py` puts the
    real one back by asking for the `real_tokenizer` fixture, and the bundle is
    part of the package, so that fixture does not reach the network either.
    """
    monkeypatch.setattr(tokens, "_openai_encoding", lambda: _FakeEncoding())


@pytest.fixture(autouse=True)
def english_window() -> None:
    """Pin the window's language to English, whatever locale this machine is in.

    `slife2.libs.harness.i18n` resolves the language from the OS at import, and a
    contributor's Chinese Windows answers `zh` — which would flip every string
    the TUI draws and turn the suite's English assertions (`"Arguments"`,
    `"restored 3 turns"`, `"running"`, `"Switched to "` …) red for a reason that
    has nothing to do with the change being tested.  Pinning here keeps those
    assertions about the code, and it is autouse because the tests it protects
    are the ones that never mention a language: a widget test asserting on a
    panel's words has no idea it is asserting on a translation.

    It is set *before* each test rather than restored after, so a test that
    switches language (`tests/tui/test_i18n.py`) cannot leak into the next one
    in either direction.
    """
    from slife2.libs.harness.i18n import set_language

    set_language("en")


@pytest.fixture
def tokenizer_resolver():
    """The real vocabulary resolver, for a test that wants to drive the load itself.

    Handed out rather than patched back in place, because what such a test wants
    is usually to decide *how* the load goes — `tests/libs/turn/test_tokens.py`
    makes it raise,
    to check that a failure is paid for once rather than once per message.
    """
    return _REAL_RESOLVER


@pytest.fixture
def real_tokenizer(monkeypatch: pytest.MonkeyPatch, tokenizer_resolver) -> None:
    """Undo `no_tokenizer_download`, for the tests that are *about* the tokenizer.

    The vocabulary ships with the package, so this does not reach the network;
    a checkout whose bundle is missing skips with the packaging defect named
    rather than fetching to cover it.
    """
    bundled = tokens._BUNDLED_CACHE / tokens._CACHE_KEY
    if not bundled.is_file():
        pytest.skip(f"the bundled o200k_base vocabulary is missing: {bundled}")
    monkeypatch.setattr(tokens, "_openai_encoding", tokenizer_resolver)
