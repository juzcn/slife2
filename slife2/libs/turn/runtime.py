"""The middle of a turn: its peers, its model, and the context it runs on.

The agent server and the agent-task server each own the *edges* of a turn.
One keeps conversations — a registry, an inbox, a tap and a record; the other
keeps one detached loop and a hand-over.  What both were building is this
middle: the model clients, the context, hub and cabinet connections,
`restore`, the tool-list trim, the fitting of an oversized result, and
`AgentLoop`'s construction.  It was maintained twice, so a change to the
rebuild, the dump or the trim could reach one server and not the other; here it
is once.

**A runtime builds a turn; it does not run one.**  The order `restore` →
`rebuild` → `make_loop` → `run_turn` → `trim` is the caller's, because the
edges decide it.  What this supplies is the I/O every such turn makes and the
strict reading of the context store's answers.

**The context flow is the selected kind's.**  The rebuild and compaction
pipelines, the decision shaping and the tool bodies live in the kind's own
package under `slife2.libs.live_context.kinds`; this module is the transport
(`context_tool`, `helper_reply`) the kind's agent-side half asks through, and
the `restore` call that dispatches to it.  Nothing here imports a kind: the
runtime is resolved from `policy.kind` through
`slife2.libs.live_context.registry`.

**The store is the server's.**  `restore` takes the conversation's messages and
answers with a replacement; adopting it is the server's step, because the
object that holds the messages is the server's — the agent's `Loop`, or a
task's local list.  Nothing here knows how a conversation is keyed beyond the
`(agent, subagent)` every hop carries, and nothing here records or delivers:
those are the policies the two callers argue for themselves.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from fastmcp import Client

import slife2.helpers.timeouts as _T
from slife2.clients.model import MCPBackend, open_backend
from slife2.libs.harness import dumps
from slife2.libs.harness.async_tasks import Deliver
from slife2.libs.harness.dumps import Compress
from slife2.libs.host.config import (
    A2A_SERVER_NAME,
    API_SERVER_NAMES,
    CABINET_SERVER_NAME,
    CONTEXT_SERVER_NAME,
    REMOTE,
    TOOLHUB_SERVER_NAME,
    Config,
    for_the_call,
)
from slife2.libs.live_context.contract import (
    Applied,
    HelperArguments,
    HelperReply,
    MessagesPolicy,
    Rebuilt,
    Restored,
    measured_tokens,
    selection_from_arguments,
)
from slife2.libs.live_context.registry import kind_runtime
from slife2.libs.model.base import LLMBackend
from slife2.libs.plugin.audience import (
    ConversationId,
    conversation_key,
    conversation_meta,
)
from slife2.libs.plugin.protocol import (
    close_server,
    open_server,
    tool_payload,
    unreadable,
)
from slife2.libs.turn.loop import AgentLoop
from slife2.libs.turn.messages import Message, ToolCall
from slife2.libs.turn.policy import ToolResultPolicy
from slife2.libs.turn.tools import (
    ApprovalRequest,
    ApprovalVerdict,
    ToolRegistry,
)

logger = logging.getLogger(__name__)

# Re-exported for the tests and servers that imported the shared report shapes
# from this module before the context flow moved to the kind packages.
__all__ = [
    "Applied",
    "HelperArguments",
    "HelperReply",
    "ModelRef",
    "Rebuilt",
    "Restored",
    "TurnRuntime",
    "measured_tokens",
    "selection_from_arguments",
]


@dataclass(frozen=True)
class ModelRef:
    """A model reference and the three facts needed to reach it.

    `reference` is `provider/model` — the cache key and the name a turn's record
    carries.  The other three are what `open_backend` is built with, resolved
    by the caller because a conversation resolves them once and keeps them; a
    task resolves them from the live config each time it runs, because it has
    no conversation to keep them on.
    """

    reference: str
    provider: str
    api: str
    model_id: str


class TurnRuntime:
    """The peers, the model and the context calls one turn is built on."""

    def __init__(
        self,
        config: Config,
        *,
        backend: LLMBackend | None = None,
        context_client: Client | None = None,
        hub_client: Client | None = None,
        cabinet_client: Client | None = None,
        a2a_client: Client | None = None,
        source: Callable[[], Config] | None = None,
    ) -> None:
        self._config = config
        self._source = source
        #: An injected backend is a test's, and it is returned as it is: only
        #: `MCPBackend` can name a conversation to a model server, and an
        #: injected one has no model server to name.
        self._backend = backend
        #: The injected peers and the ones this runtime opened are kept apart
        #: so `close` knows what it owns.  An injected client belongs to
        #: whoever handed it in.
        self._context_client = context_client
        self._hub_client = hub_client
        #: The cabinet is the agent-task turn's: the agent server keeps its own
        #: connection (it writes dumps and kept images through it as well), and a
        #: task reaches it only to resolve an `[Image:…]` key its own
        #: `attach_image` was handed.
        self._cabinet_client = cabinet_client
        #: The peer network is the approval path's, and it is optional: a
        #: machine without `a2a_peer_agent:` has nowhere to delegate.  Injected in
        #: tests, opened lazily in production.
        self._a2a_client = a2a_client
        self._a2as: dict[str, Client] = {}
        #: One connection per **endpoint**, not one per runtime.  The config is
        #: read per call (a shared server serves several homes, and each names
        #: its own `servers:` block), so two homes may point these peers at two
        #: different daemons — and one cached client would file the second
        #: home's turns under the first one's store.  Keyed by URL for the same
        #: reason `model()` keys its clients that way.
        self._contexts: dict[str, Client] = {}
        self._hubs: dict[str, Client] = {}
        self._cabinets: dict[str, Client] = {}
        #: One client per model *server* — a server speaks one wire format for
        #: every provider that uses it — and one backend per model reference,
        #: because the reference is what the backend must match.
        self._clients: dict[str, Client] = {}
        self._backends: dict[tuple[str, str], MCPBackend] = {}
        #: One opener at a time for the lazily-built connections and backends,
        #: so two turns starting together do not build two clients for one
        #: server and leak the loser.
        self._opening = asyncio.Lock()

    def current(self) -> Config:
        """The config the call in front of us is served from.

        `for_the_call` is the rule: a server built with an injected config keeps
        it, and a server wired to `load_cached` reads the file again.  The
        latter is what makes a model edit reach the next turn without a
        restart, and the former is what lets every test run with no file on
        disk.
        """
        return for_the_call(self._source, self._config)

    # ── the peers ────────────────────────────────────────────────────────

    async def _open_peer(
        self,
        injected: Client | None,
        cache: dict[str, Client],
        server: str,
        *,
        name: str,
        fallback_tool: str,
        timeout: float | None = None,
    ) -> Client:
        """One lazily-opened peer: injected, cached by address, or opened once.

        **The three peers are one mechanism**, and this is it.  An injected
        client belongs to whoever handed it in and is returned as it is.  The
        address is read per call, from the config the call is served from
        (`current`), because this process may serve several homes and each may
        name a different daemon.  The connection is kept per address, so the
        common one-home case still opens once.  And the lock makes two turns
        starting together build one client for one server rather than two and
        leak the loser.

        `timeout` is the connection's request deadline where the peer wants
        one; None leaves every request's patience to the call that makes it.
        """
        if injected is not None:
            return injected
        url = self.current().server(server).url
        held = cache.get(url)
        if held is not None:
            return held
        async with self._opening:
            held = cache.get(url)
            if held is None:
                held = await open_server(
                    url, name=name, fallback_tool=fallback_tool, timeout=timeout
                )
                cache[url] = held
            return held

    async def memory(self) -> Client:
        """The context plugin, opened on first use.

        Opened once per endpoint and kept for the process, like every peer
        here: a handshake per turn would be a handshake per turn.  A context
        plugin that is not there **raises** — a turn whose context cannot be
        restored is a turn that should not run — and this is the peer whose
        absence is felt soonest.

        The address is read per call and the connection kept per address
        (`_open_peer`).
        """
        return await self._open_peer(
            self._context_client,
            self._contexts,
            "context",
            name=CONTEXT_SERVER_NAME,
            fallback_tool="remember",
            timeout=_T.timeouts.work.context,
        )

    async def hub(self) -> Client:
        """The toolhub, opened on first use.

        **Never optional.**  Every plugin's tools are in the hub rather than in
        the server that runs the turn, so a system whose toolhub is missing is
        not a system with no tools — it is a system that has come apart, and it
        fails the turn like any other missing peer.  A hub that is there and
        whose *upstreams* are not is the operator's configuration and is not an
        error at all.

        The address is read per call and the connection kept per address
        (`_open_peer`).

        **No request deadline on the connection**: `timeout=` on the
        connection is a clock on every request that crosses it, so a listing's
        patience would become the deadline for a tool call.  The asks made of
        the hub state their own patience where they are made.
        """
        return await self._open_peer(
            self._hub_client,
            self._hubs,
            "toolhub",
            name=TOOLHUB_SERVER_NAME,
            fallback_tool="list_tools",
        )

    async def cabinet(self) -> Client:
        """The cabinet, opened on first use.

        **The harness's route to the cabinet**, for the two things no hub row
        carries: a tool result too large for the conversation (`dump_save`) and
        an image (`image_save`, and the `[Image:…]` key an `attach_image` is
        handed).  Both servers write through it — the agent server for its
        conversation's turns, a task for the turns of the maker it stands in
        for.  Opened lazily: a turn with no oversized result and no picture in
        it must not depend on the cabinet at all.

        The address is read per call and the connection kept per address
        (`_open_peer`).
        """
        return await self._open_peer(
            self._cabinet_client,
            self._cabinets,
            "cabinet",
            name=CABINET_SERVER_NAME,
            fallback_tool="dump_read",
        )

    async def a2a(self) -> Client | None:
        """The peer network's plugin, or None when this home is not on it.

        **Optional, unlike the hub.**  A machine without `a2a_peer_agent:` has no
        post to delegate an approval to, and the caller refuses with the
        sentence that says so rather than opening a connection to nothing.
        An injected client belongs to whoever handed it in and wins.
        """
        if self._a2a_client is not None:
            return self._a2a_client
        if not self.current().peer_agent.configured:
            return None
        return await self._open_peer(
            None,
            self._a2as,
            REMOTE.plugin_key,
            name=A2A_SERVER_NAME,
            fallback_tool=REMOTE.tool("list"),
        )

    def compress_for(
        self,
        identity: ConversationId,
        *,
        home: str = "",
        policy: ToolResultPolicy | None = None,
    ) -> Compress:
        """How one conversation's tool results are fitted into it.

        **A fixed rule, not a model call** (SDD §5.2.4).  Under the selected
        `messages.tool_result` policy's `bytes` the result goes in as it came.
        Over it the whole output is saved as a dump — a file, keyed by the
        call — and the selected policy fits the conversation's window of it:
        its head (`keep_head_dump`) or its head and tail (`keep_head_tail_dump`),
        with the address: the `[DUMP:…]` marker, the size of the file, and the
        readers that open it.  The bound is one UTF-8 byte length, the same
        number the cabinet's readers cap themselves with; no vocabulary is
        touched on this path.

        **Saving is the one step that must succeed.**  The marker promises a
        file; a conversation carrying a marker whose file is not there would be
        a bound with no way back, and it would look like success.  So a cabinet
        that cannot answer fails the turn.  There is no fallback: nothing here
        guesses what went wrong.

        `home` and `policy` are for a caller acting for a turn that outlives
        the call that built it: an agent task names its maker's home and the
        policy (kind and `bytes`) that home's config selected when the task was
        built, because the ambient answers afterwards belong to the daemon
        (`AgentTask.home`).
        """

        async def compress(call: ToolCall, text: str) -> str:
            selected = (
                policy if policy is not None else self.current().tool_result_policy
            )
            window = selected.settings.bytes
            if dumps.text_size(text) <= window:
                return text
            client = await self.cabinet()
            answer = await client.call_tool(
                "dump_save",
                {"call": call.id, "output": text, "tool": call.name},
                meta=conversation_meta(*identity, home=home),
                timeout=_T.timeouts.work.hub,
            )
            payload = tool_payload(answer)
            where = payload.get("path")
            size = payload.get("size")
            if (
                not isinstance(where, str)
                or not where
                or not isinstance(size, int)
                or isinstance(size, bool)
                or size < 0
            ):
                # The row was written, but the answer that names its file is
                # not this build's shape — a daemon from another build, which
                # is a harness failure and not a tool the model can correct.
                raise unreadable(
                    "the cabinet", "return the dump's path and size", payload
                )
            return selected.fit(
                call=call.id, text=text, where=where, size=size, budget=window
            )

        return compress

    async def model(self, identity: ConversationId, model: ModelRef) -> LLMBackend:
        """A backend bound to one conversation, opened on first use.

        **Keyed by the model reference and the server URL**, because the
        `MCPBackend` carries the model id it was built with and a cache keyed by
        provider would hand the second of two conversations on one provider the
        first one's model.  The URL is half of the key because one process serves
        every home: two homes may use the same `provider/model` reference while
        their configs point `servers.<api>.url` at different daemons — and a
        cache keyed by the reference alone sent one home's history to the
        other's endpoint (or kept an edited URL's old backend for ever).  The
        conversation key is not cached: `with_key` hands back a view of the
        shared backend carrying this conversation's `(agent, subagent)`, so it
        reaches the model server on every call without splitting the cache.
        """
        if self._backend is not None:
            return self._backend
        url = self.current().server(model.api).url
        held = self._backends.get((model.reference, url))
        if held is None:
            async with self._opening:
                held = self._backends.get((model.reference, url))
                if held is None:
                    client = self._clients.get(url)
                    if client is None:
                        client, _ = await open_backend(
                            url,
                            model.model_id,
                            provider=model.provider,
                            name=model.reference,
                            # Checked against the name the protocol's server
                            # advertises, so a URL pointed at the wrong
                            # backend is caught here rather than at the first
                            # turn.
                            server_name=API_SERVER_NAMES[model.api],
                        )
                        self._clients[url] = client
                    held = MCPBackend(
                        client,
                        model.model_id,
                        provider=model.provider,
                        name=model.reference,
                    )
                    self._backends[(model.reference, url)] = held
                    logger.info("model %s via %s", model.reference, url)
        return held.with_key(*identity)

    # ── the context transport ───────────────────────────────────────────

    async def context_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        """One context-plugin RPC, as its structured answer payload."""
        payload = tool_payload(
            await (await self.memory()).call_tool(name, arguments)
        )
        return payload

    async def helper_reply(
        self, helper: str, arguments: dict[str, Any]
    ) -> HelperReply:
        """One `__<tool>_helper` call: its raw answer, or its LLM failure.

        **Only the answer's own shape is read strictly.**  `arguments` is text
        or a mapping and `failure` is text; a payload that is not that is a
        context store from another build (`unreadable`, SDD Appendix C).  A
        transport failure is not a helper failure and is not caught here — it
        propagates and fails the turn like any unreachable plugin, while the
        helper's own LLM failure is the `failure` the harness writes into the
        tool's pair.
        """
        payload = tool_payload(
            await (await self.memory()).call_tool(helper, arguments)
        )
        answer = payload.get("arguments")
        failure = payload.get("failure")
        if not isinstance(answer, (str, dict)) or not isinstance(failure, str):
            raise unreadable("the context store", "return the helper's answer", payload)
        return HelperReply(arguments=answer, failure=failure)

    async def restore(
        self,
        identity: ConversationId,
        messages: list[Message],
        *,
        policy: MessagesPolicy | None = None,
    ) -> Restored:
        """Put a conversation back on the context it had when it last stopped.

        Called once, when the loop is built.  The answer replaces the list
        wholesale, because a context half this runtime's and half the store's is
        not a context either of them knows — and the *caller* does the
        replacing, because the list is the caller's.

        **The kind owns the answer's reading.**  The selected policy's runtime
        decodes the stored live state and validates the store's answer; this
        method only resolves the runtime from the policy and calls it.
        `policy` is the conversation's snapshot; a direct caller that has none
        uses the live config's selected policy.
        """
        if policy is None:
            policy = self.current().messages_policy
        runtime = kind_runtime(policy)
        return await runtime.restore(self, identity, messages)

    # ── the turn boundary ────────────────────────────────────────────────

    async def make_loop(
        self,
        identity: ConversationId,
        model: ModelRef,
        tools: Callable[[], Awaitable[ToolRegistry]],
        *,
        refresh: Callable[[], Awaitable[ToolRegistry]] | None = None,
        approve: Callable[[ToolCall, ApprovalRequest], Awaitable[ApprovalVerdict]]
        | None = None,
        surface: Callable[[ToolCall, dict[str, Any]], Awaitable[tuple[str, bool]]]
        | None = None,
        deliver: Deliver | None = None,
        compress: Compress | None = None,
        media: Callable[
            [ToolCall, Sequence[dict[str, Any]], list[Message]], Awaitable[str]
        ]
        | None = None,
        present: Callable[[list[Message]], list[Message]] | None = None,
        live_id: Callable[[Sequence[Message], int], str] | None = None,
        background: bool = True,
    ) -> AgentLoop:
        """Build the loop a turn runs in.

        **The backend is opened before the tool list is asked for**, which is
        the order both servers use: a model that cannot be reached fails the
        turn before the hub is bothered.

        `tools` builds the first registry; `refresh` builds the one asked for
        before every model call.  They are two callables rather than one
        because the agent server deliberately does not hand its observer to the
        first build — a display has no turn to report on yet — and a change to
        either must reach the same place.  A task passes the same factory for
        both.  `deliver` stays None for a task: a task is one turn, so there is
        no later turn for a background result to arrive in.  The result is kept
        for `check_async` instead, and the startup sentence says so
        (`slife2.libs.harness.async_tasks.started`).
        """
        backend = await self.model(identity, model)
        return AgentLoop(
            backend,
            await tools(),
            refresh=refresh,
            approve=approve,
            surface=surface,
            deliver=deliver,
            compress=compress,
            media=media,
            present=present,
            # The same policy's message-id scheme the view annotates with, so
            # an event names the message a compaction would hide.
            live_id=live_id,
            # **The conversation, for the two async tools.**  A task id is not
            # a capability: a model that learns another conversation's id must
            # not be able to poll or cancel that call (`Task.scope`).  Taken
            # here, where the identity and the caller's home are both in hand.
            background_scope=conversation_key(*identity),
            # A task passes False: it is one turn, and its background results
            # would land in a registry no later turn of it can read.
            background=background,
        )

    async def close(self) -> None:
        """Close what this runtime opened, and forget it so the next call
        reopens.

        **Only what it opened.**  An injected client belongs to whoever handed
        it in.  Closing is not enough without clearing: a lifespan is not the
        process's lifetime over the in-memory transport, so a client left here
        after being closed is one the next session is handed already shut, and
        every turn of that session fails at its first hop.  Clearing is what
        lets `memory()` and `hub()` open again.

        No lock is taken: a close racing an open is the lifespan's own
        boundary, and a cancellation arriving here must still win.
        """
        for client in self._clients.values():
            await close_server(client)
        self._clients.clear()
        self._backends.clear()
        for client in self._contexts.values():
            await close_server(client)
        self._contexts.clear()
        for client in self._hubs.values():
            await close_server(client)
        self._hubs.clear()
        for client in self._a2as.values():
            await close_server(client)
        self._a2as.clear()
        for client in self._cabinets.values():
            await close_server(client)
        self._cabinets.clear()
