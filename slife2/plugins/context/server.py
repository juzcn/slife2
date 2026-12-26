"""slife2-context — a conversation's memory, and the context it runs on.

**The turn log and the decision about it are one plugin, because they are one
subject.**  It records every turn, it answers what was said before, it decides
which turns the next turn runs on, and it is the thing that puts a conversation
back on its feet after a restart.  The turns themselves come from the library
(`slife2.libs.store.db`): the plugin imports the store directly for the restore
path rather than reaching it over MCP, so the whole plugin is that import with a
serve face on it.

Turns are a library, not a plugin
---------------------------------
The turns have exactly one writer — this plugin — and the catalogue has exactly
one writer — the hub; "one writer" is a property of a SQLite file rather than of
a server.  `TurnStore` is therefore imported by the process that writes it, and
this plugin is a serve face over that import: one holder of the schema, one
embedder hop, one startup pass over every file, for the half it owns.

The two decision models, and where they sit in a turn
-----------------------------------------------------
**This plugin owns the store and the model transport; the selected kind owns
its flow.**  A home's `context.yaml` selects a `messages.live_context` kind
(`slife2.libs.live_context`), and each kind's package carries its decision
shaping and its own pipeline (`store_restore`, `store_rebuild`, `store_helper`,
`store_trim`).  This module resolves the runtime from the policy the call's
home selects (`registry.kind_runtime`) and dispatches to it — nothing here
imports a kind package, so a different kind changes no line of this server.
The `restore`, `rebuild`, `trim` and `__<tool>_helper` endpoints are the
plugin's RPC faces of that contract; the agent servers reach the same runtime
for the turn-side half.

```
send_message
  └─ the first message for a key → restore      ← the exit-time context, replayed
  └─ per turn, inside the lock:
       run the turn (the loop appends the message)
       first boundary → __<select tool>_helper → _context_rebuild   (dual)
                                                     ← keep ∪ recall, one decision call
                                                       (a second keep when recall finds candidates)
       each compact_at crossing → __<trim tool>_helper → _context_compact  (dual)
                                                     ← what the turn still needs,
                                                       one decision call
       save                                           the new turn joins the live state
```

**The helpers are agent-invisible.**  Each is a `__`-prefixed tool on this
plugin with no model audience; the agent never sees it, no pair is written
under its name, and the forced tool call advertises the real harness tool with
its own schema.  Its only failure is its own model call failing: it returns
`{"arguments": …, "failure": …}`, and the harness writes the tool's pair with
`argument assembly failed: <reason>` as its result — the failure counts against
the tool the agent knows — and runs nothing.  A kind whose tools are
parameterless (the decision asked inside the tool body) declares no helper and
this plugin registers none for it.

**The decisions are one contract.**  `_ask_model`, `_ask_selector` and
`_ask_screen` are the plugin's decision seams: tests inject them, and the
production ones shape the call through the kind's `decision_call` and send it
with `_stream_chat`.  **The answer is raw arguments and is not parsed here**
for the parameterized dual tools: the harness calls `_context_rebuild` /
`_context_compact` with them, and those tools check legality and answer with a
tool error when the arguments are wrong.  The agent reads that error and can
correct the call itself.  There is no repair round and no second check.

**`restore` is the harness's API and not the model's.**  `rebuild` is this
plugin's API and not the model's either — it is reached through the kind's
*harness tool*: LLM-visible, auto-invoked at the first boundary, and written
into the conversation as a pair whose answer reports what was kept and recalled
(`slife2.libs.turn.tools` tells the two words apart).  The model has
`turn_list`, `turn_read` and the selected kind's harness tools; the helpers
assemble a parameterized tool's arguments for the harness and are never shown
to the model; the decision model still decides the selection, and the footnote
it reads on each turn is how it says what it wants kept without calling
anything (`slife2.libs.turn.context`).

What is deliberately absent
---------------------------
**The trim.**  The ceiling is held by the per-turn rebuild selecting against the
window; a trim after each save would additionally bound what the selection
missed.  With the rebuild on, the *selection* is the bound, and the trim would
stand behind it as a guard for what no selection can see in advance — a turn
whose tool results ballooned while it ran.  That guard is a separate change and
it is named in SDD §14.2 rather than half-built here; what this plugin owes it is
the persisted list and the write that maintains it, which both are.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Protocol

from fastmcp import Client, Context, FastMCP
from fastmcp.exceptions import ToolError

from slife2.clients.embedder import EmbedderConnection
from slife2.helpers.threads import off_loop
from slife2.lab.trace import write_event
from slife2.libs.host.config import (
    API_SERVER_NAMES,
    CONTEXT_SERVER_NAME,
    Config,
    for_the_call,
    load_cached,
)
from slife2.libs.host.context_config import TraceSettings
from slife2.libs.host.paths import agents_dir, home, home_key
from slife2.libs.live_context.contract import (
    DecisionMaterial,
    MessagesPolicy,
    StoreServices,
    Unanswered,
    tool_for,
)
from slife2.libs.live_context.registry import kind_runtime
from slife2.libs.paging import page_window
from slife2.libs.plugin.audience import FOR_THE_MODEL
from slife2.libs.plugin.protocol import (
    close_server,
    conversation_reader,
    describe,
    house_server,
    open_server,
    serve_plugin,
    unreadable,
)
from slife2.libs.plugin.vocabulary import TURN_SUMMARIZE
from slife2.libs.store.answer import search_answer
from slife2.libs.store.db import (
    LiveAppend,
    MissingTurns,
    TurnStore,
    UnreadableTurns,
    read_store_for,
    store_for,
)
from slife2.libs.store.index import MAX_PAGE, Embedder, page_limit, time_window
from slife2.libs.store.textindex import terms
from slife2.libs.turn.context import failure_text
from slife2.libs.turn.messages import StreamChatResult, ToolSpec, Usage

logger = logging.getLogger(__name__)

SERVER_NAME = CONTEXT_SERVER_NAME

#: This server's key in the config's `servers:` table, and the name the agent
#: server connects to it by.
CONFIG_KEY = "context"

#: The page a `turn_list` that names no size gets — the same convention every
#: listing in this system uses (`slife2.libs.paging.page_window`): a caller
#: that names no size must not get the smallest legal page.
DEFAULT_TURN_PAGE = 20

INSTRUCTIONS = (
    "One conversation's memory, addressed by `(agent, subagent)`. Call "
    "`remember` after a turn: it is a record, not an interpretation, and it "
    "writes what it is given. `turn_list` browses, `turn_search` finds a turn by "
    "what it was about or by an exact string from its record (a path, a command, "
    "an error, a tool name), `turn_summarize` annotates one for the words leg, "
    "and "
    "`turn_read` returns one turn whole — all four are the model's, and none "
    "names an agent, because they answer about the conversation the call came "
    "from. `restore` and `rebuild` are the harness's: they decide which turns a "
    "conversation is made of, and no model calls them."
)


#: The decision-model call, as a seam: the conversation in, the decision tool's
#: raw argument text out.  A test injects one; production uses the model server
#: named by the conversation's model.
#:
#: **One call, and no parse.**  The text is handed to the tool the arguments are
#: for; that tool checks legality and answers with a tool error when they are
#: wrong.  There is no repair round and no second check here.
class DecisionModel(Protocol):
    def __call__(
        self,
        agent: str,
        subagent: str,
        model: str,
        messages: list[dict[str, Any]],
        *,
        usage: str = "",
    ) -> Awaitable[str]: ...


class Selector(Protocol):
    """The live compaction selector, as a seam: the view and its candidates in,
    the selection tool's raw argument text out.

    One call and no parse, for `DecisionModel`'s reason: `_context_compact` checks
    the arguments it receives.
    """

    def __call__(
        self,
        agent: str,
        subagent: str,
        model: str,
        messages: list[dict[str, Any]],
        selectable: list[str],
        *,
        usage: str = "",
    ) -> Awaitable[str]: ...


class Screener(Protocol):
    """The recall screen, as a seam: the complete context in — the turns kept
    in hand and the recalled turns together, in time order — the screen tool's
    raw argument text out.

    One call and no parse here, for `DecisionModel`'s reason: `_screen_into`
    reads the reply and treats an unreadable one as a failed screen.
    """

    def __call__(
        self,
        agent: str,
        subagent: str,
        model: str,
        messages: list[dict[str, Any]],
    ) -> Awaitable[str]: ...


async def _ask_material(
    config: Config,
    clients: dict[str, Client],
    opening: asyncio.Lock,
    agent: str,
    subagent: str,
    model: str,
    role: str,
    material: DecisionMaterial,
    *,
    usage: str = "",
) -> str:
    """One forced decision call, shaped by the selected kind and sent silently.

    **The kind shapes; the plugin transports.**  The policy's runtime
    (`registry.kind_runtime`) builds the message list, the forced tool and its
    log label from the material (`MessagesRuntime.decision_call`); this
    function calls the model server's `stream_chat` with that tool forced and
    returns the call's raw argument text.

    **The call is structured.**  The one tool advertised is the kind's, forced
    by `tool_choice`, with the reply schema as its `parameters`; the
    instruction the kind wrote travels as a message.  A model left free in a
    tool-heavy conversation continues the conversation's own calls instead of
    deciding; a forced tool has nowhere else to put the answer.

    **The tool is named, not run.**  For the decision tools the forced name is
    the real tool's; a recall screen has no real tool and names its own
    internal one, whose call is consumed inside the rebuild and never enters a
    conversation.  This function talks to the model server directly and never
    the toolhub: what comes back is a tool *call*, and its arguments are the
    decision the caller applies.  Nothing in this path dispatches a tool, so a
    name that is also a live tool executes nothing.

    **The answer is the raw argument text, unchecked.**  No parser runs here
    and nothing is asked twice: the kind's pipeline checks the answer.  A
    provider that answers with prose or another tool is `Unanswered`, which
    the caller reports the same way.

    **Thinking is off, and the temperature is zero.**  A thinking endpoint
    rejects a forced `tool_choice` (DeepSeek answers 400), and the structured
    call is what makes the answer readable; the turn's own calls keep the
    configured thinking.  A decision is a selection, not prose, so sampling can
    only add variance to the same answer.

    The transport's rules — the kept client, the silence, the absence of a
    timeout and the refusal of an unreadable answer — are `_stream_chat`'s.
    """
    runtime = kind_runtime(config.messages_policy)
    plan = runtime.decision_call(role, material)
    tool = ToolSpec(
        name=plan.tool.name,
        description=plan.tool.description,
        parameters=dict(plan.tool.schema),
    )
    result = await _stream_chat(
        config,
        clients,
        opening,
        agent,
        subagent,
        model,
        plan.messages,
        tools=[tool.to_wire()],
        tool_choice=plan.tool.name,
        thinking="disabled",
        kind=plan.kind,
    )
    return decision_arguments(result, plan.tool.name)


async def _ask_model(
    config: Config,
    clients: dict[str, Client],
    opening: asyncio.Lock,
    agent: str,
    subagent: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    usage: str = "",
) -> str:
    """The historical-turn decision, as the selected kind's raw arguments.

    The forced tool is the one the model already knows — the same name, the
    same description and the same schema it calls in a turn for the
    `dual_granularity` kind.  `usage` is the context figure the instruction
    prints — the same one the status bar and the selector read.  The call rules
    are `_ask_material`'s, and the answer is unchecked: the kind's pipeline
    checks it.
    """
    return await _ask_material(
        config,
        clients,
        opening,
        agent,
        subagent,
        model,
        "select",
        DecisionMaterial(messages=messages, usage=usage),
        usage=usage,
    )


async def _ask_selector(
    config: Config,
    clients: dict[str, Client],
    opening: asyncio.Lock,
    agent: str,
    subagent: str,
    model: str,
    messages: list[dict[str, Any]],
    selectable: list[str],
    *,
    usage: str = "",
) -> str:
    """The live selector's forced tool call, over the view the caller annotated.

    **The ids are already on the messages.**  The live view writes each
    addressable message's `[MESSAGE:{"id": …}]` annotation before the request —
    the same view the turn's own model reads — so this call adds nothing.  The
    kind shapes the forced tool and the instruction; `selectable` is the seam's
    candidate set, handed to an injected selector so a test can script an answer
    against it.
    """
    return await _ask_material(
        config,
        clients,
        opening,
        agent,
        subagent,
        model,
        "trim",
        DecisionMaterial(
            messages=messages, selectable=list(selectable), usage=usage
        ),
        usage=usage,
    )


async def _ask_screen(
    config: Config,
    clients: dict[str, Client],
    opening: asyncio.Lock,
    agent: str,
    subagent: str,
    model: str,
    messages: list[dict[str, Any]],
) -> str:
    """The recall screen's forced tool call, over the complete context.

    **The keep question over the assembled context**: the conversation sent is
    the turns kept in hand and the recalled turns together, in time order, with
    their `[TURN:…]` footnotes, plus the current message — as the kind shapes
    it (`_ask_material`).  The forced tool is the screen's own; its call is
    consumed inside the rebuild and is never written into a conversation.
    """
    return await _ask_material(
        config,
        clients,
        opening,
        agent,
        subagent,
        model,
        "screen",
        DecisionMaterial(messages=messages),
    )


async def _stream_chat(
    config: Config,
    clients: dict[str, Client],
    opening: asyncio.Lock,
    agent: str,
    subagent: str,
    model: str,
    asked: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]],
    tool_choice: str,
    thinking: str,
    kind: str,
) -> StreamChatResult:
    """One silent `stream_chat` call: the transport both decisions share.

    **The call is structured and silent.**  `tools` is the one decision tool and
    `tool_choice` forces it, so the provider returns a tool call rather than
    content; `thinking` is the per-call override that makes a forced choice
    legal on a thinking endpoint.  No progress handler is passed, which is what
    makes the call silent: the server reports progress only to a caller that
    asked for a token, so a decision reaches no transcript and no observer by
    construction rather than by a filter somebody has to remember.

    The client is opened once per *model server* and kept for the process — the
    agent server's arrangement, for the agent server's reason: a handshake per
    call is a handshake per call.  Keyed by URL because a server speaks one wire
    format for every provider that uses it.

    **No timeout of its own.**  This is a model call like the turn's own, so it
    is bounded where every model call is — the provider's own limits inside the
    model server — and a slow answer only makes the turn late.  A second, shorter
    clock here was a knob with no job: it turned a working-but-slow provider
    into a refused decision, and the refusal looked exactly like a broken one.

    **An answer this build cannot read is refused, not read as a silent one.**
    FastMCP leaves `CallToolResult.data` as `None` whenever the far end sent no
    structured content, and `StreamChatResult.from_wire(None)` builds an empty
    result — so a model server from another build would arrive here as "the model
    answered with nothing": the caller raises, logs the call as failed and keeps
    the context, with the log pointing at the model's output rather than at the
    transport.  `slife2.clients.model` raises for exactly this on the loop's own
    hop, and this is the same check with the same sentence, because the cause is
    the same: a daemon from another build.
    """
    name, provider, settings = config.resolve(model)
    url = config.server(provider.api).url
    async with opening:
        if url not in clients:
            clients[url] = await open_server(
                url,
                name=API_SERVER_NAMES[provider.api],
                fallback_tool="stream_chat",
            )
    result = await clients[url].call_tool(
        "stream_chat",
        {
            "provider": name,
            "model": settings.model,
            "agent": agent,
            "subagent": subagent,
            # The model server's usage line says whose call it served and what
            # kind: reading the decision apart from the turn's own calls is the
            # whole reason the word travels.
            "kind": kind,
            "tools": tools,
            "tool_choice": tool_choice,
            "thinking": thinking,
            # **Zero sampling.**  The decision is a selection, so the same
            # conversation should produce the same answer; a provider that is
            # configured for variety is overridden for this call only.
            "temperature": 0.0,
            "messages": asked,
        },
    )
    if not isinstance(result.data, dict):
        raise unreadable("the model server", "return a stream_chat result", result.data)
    try:
        return StreamChatResult.from_wire(result.data)
    except KeyError as exc:
        raise unreadable(
            "the model server", "return a stream_chat result", result.data
        ) from exc


def decision_arguments(result: StreamChatResult, expected: str) -> str:
    """The decision tool's arguments, as the raw text the tool will check.

    **A call is the decision, and it has to be the forced tool's.**  A reply
    that is not that call is an `Unanswered`: no call is a model that answered
    in prose, and another tool is the continuation the forced choice exists to
    prevent.  A damaged call (the expected tool, unreadable arguments) keeps the
    model's own argument text (`raw_arguments`), so the tool that receives it
    names what was wrong.
    """
    if not result.tool_calls:
        raise Unanswered("the reply held no tool call")
    call = result.tool_calls[0]
    if call.name != expected:
        raise Unanswered(f"the reply called {call.name!r}, not {expected!r}")
    if call.raw_arguments is not None:
        return call.raw_arguments
    return json.dumps(call.arguments, ensure_ascii=False)


def build_server(
    config: Config,
    *,
    source: Callable[[], Config] | None = None,
    embedder: Embedder | None = None,
    ask: DecisionModel | None = None,
    select: Selector | None = None,
    screen: Screener | None = None,
) -> FastMCP:
    """Build the context server.

    `embedder` and `ask` are injectable so the whole plugin — save, read, recall,
    restore, rebuild — can be exercised over the in-memory transport with no
    network at all.  In production the embedder is opened once against the
    embeddings server, because a turn is written with its vector in one
    transaction and a store that cannot embed stores nothing; and `ask` is the
    real model call, opened once per model server.  `screen` is the recall
    screen's seam, injectable for the same reason.

    `ask` is the *decision's* seam rather than the transport's, which is the one
    worth having: what a test of a rebuild wants to vary is what the model
    answered, and a fake model server would make it vary the wire instead.
    The mechanical half a rebuild runs is the policy `config.messages_policy`
    resolves from the home's `context.yaml` (`slife2.libs.turn.policy`); a
    test varies it by handing in a config whose `context_config` defines
    another policy.  The trace switch is the same file's `trace:` section.
    """
    #: The embedder, opened on first use.
    #:
    #: **One per home**, because the endpoint comes from `servers:` and is the
    #: machine's, while the model and its width come from the embeddings
    #: plugin's `describe` — which answers for the home the call came from.
    #: One connection for the process would fix the first home's model on every
    #: other, and an index built at one width cannot be searched at another.
    #: The hub states the same rule for its catalogue (`embedding_for`).
    embeddings: dict[str, EmbedderConnection] = {}

    def embedding_for() -> EmbedderConnection:
        """The embedder of the home this call is for, opened on first use."""
        found = embeddings.get(home_key())
        if found is None:
            found = EmbedderConnection(current(), embedder=embedder)
            embeddings[home_key()] = found
        return found

    async def embedding_of_call() -> Embedder:
        """The embedder of the home this call is for, ready to use."""
        return await embedding_for().get()

    def current() -> Config:
        """The config this call is served from, not the one this daemon started on.

        This process is shared by every home on the machine, and the model a
        `rebuild` names comes from the caller's conversation.  Resolving that
        reference against the daemon's own `slife2.yaml` made every rebuild in a
        second home fail as a `ConfigError` — swallowed as "keep the context",
        so recall never ran there.  `for_the_call` is the rule the agent server
        and the hub already use.
        """
        return for_the_call(source, config)

    async def write_trace(
        trace: TraceSettings, trace_root: Path, event: dict[str, Any]
    ) -> None:
        """Append one rebuild event, when this home asked for tracing.

        **Instrumentation, never a failure.**  A trace that cannot be written
        is logged and the rebuild continues: the research record must not take
        a conversation down with it.
        """
        if not trace.enabled:
            return
        try:
            await off_loop(
                write_event,
                trace_root,
                str(event.get("agent") or ""),
                str(event.get("subagent") or ""),
                event,
            )
        except Exception as exc:  # noqa: BLE001 — instrumentation, not the work
            logger.warning(
                "context_trace_failed reason=%s", failure_text(exc)
            )

    #: Files whose indexes have been brought up to date, once per process.  A
    #: file created after the startup pass is not re-synced: its own save writes
    #: the vector for the turn it is saving, and the only thing a sync would add
    #: is re-embedding turns that do not exist yet.
    synced: set[Path] = set()

    #: **The check and the sync are one step per file.**  Two callers reaching
    #: a file created after the startup pass together would both run `indexed`
    #: — the membership check sits before a network-length await — and both
    #: place vectors for the same turns: `turn_chunk` has no uniqueness on
    #: `(turn_id, chunk_index)`, so the duplicates persist, consume KNN places
    #: and inflate the index's vector count.  A lock per path makes the second
    #: caller wait and then see the mark.
    syncing: dict[Path, asyncio.Lock] = {}

    async def indexed(store: TurnStore, model: Embedder) -> None:
        """Bring one file up to date with `model`, or say why it cannot be."""
        await store.sync_indexes(model)
        status = store.index_status(model)
        if not status["ready"]:
            raise RuntimeError(
                f"the turns at {store.path} cannot be searched semantically: "
                + "; ".join(status["problems"])
            )
        synced.add(store.path)
        logger.info("indexed %s (%s)", store.path, status)

    async def sync_once(store: TurnStore) -> None:
        """Bring one file up to date once, whoever asks first (`syncing`)."""
        if store.path in synced:
            return
        lock = syncing.setdefault(store.path, asyncio.Lock())
        async with lock:
            if store.path not in synced:
                await indexed(store, await embedding_of_call())

    async def store_of(agent: str, subagent: str) -> TurnStore:
        """One conversation's store, with its indexes brought up to date."""
        store = await off_loop(store_for, agent, subagent)
        await sync_once(store)
        return store

    async def read_store_of(agent: str, subagent: str) -> TurnStore | None:
        """As `store_of`, for a read: `None` when the conversation was never written.

        **A read must not create the conversation it is reading.**  See
        `slife2.libs.store.db.read_store_for` — a stale subagent name would
        otherwise come back as a directory with no record.
        """
        store = await off_loop(read_store_for, agent, subagent)
        if store is not None:
            await sync_once(store)
        return store

    @asynccontextmanager
    async def lifespan(_server: FastMCP) -> AsyncGenerator[dict[str, Any]]:
        """Start without touching any home's stores.

        **A store is brought up to date on first use**, by the call that is for
        its home and with that home's embedding model (`sync_once`).  A daemon
        that walked every known home at start-up would be doing work nobody
        asked for, and one home from another build — a file or configuration
        this build refuses — would take the daemon down before it served anyone.
        The refusal belongs to the call that uses it.

        The hook still owns what the process opened: one embedder per home and
        one connection per model server, closed on the way out.
        """
        try:
            yield {}
        finally:
            # Both halves of what this process holds open: the embedder it opened
            # for a call, and one connection per model server it was asked to
            # decide with.  Cleared as well as closed, because this hook is not
            # the process's lifetime over the in-memory transport — a client left
            # in place is one the next session is handed already shut, and every
            # `rebuild` of it would fail at its first ask.
            for connection in embeddings.values():
                await connection.close()
            for client in list(model_clients.values()):
                await close_server(client)
            model_clients.clear()

    mcp: FastMCP = house_server(
        SERVER_NAME, instructions=INSTRUCTIONS, lifespan=lifespan
    )

    #: The decision-model call: one client per model server kept for the
    #: process, and one opener at a time for the lazily-built connections.
    model_clients: dict[str, Client] = {}
    opening = asyncio.Lock()

    injected_ask = ask
    injected_select = select
    injected_screen = screen

    async def ask_seam(
        agent: str,
        subagent: str,
        model: str,
        material: DecisionMaterial,
        *,
        usage: str = "",
    ) -> str:
        """The selected kind's durable decision: an injected model or the real call."""
        if injected_ask is not None:
            return await injected_ask(
                agent, subagent, model, material.messages, usage=usage
            )
        return await _ask_model(
            current(),
            model_clients,
            opening,
            agent,
            subagent,
            model,
            material.messages,
            usage=usage,
        )

    async def select_seam(
        agent: str,
        subagent: str,
        model: str,
        material: DecisionMaterial,
        *,
        usage: str = "",
    ) -> str:
        """The live selector: an injected selector or the real call."""
        if injected_select is not None:
            return await injected_select(
                agent,
                subagent,
                model,
                material.messages,
                material.selectable,
                usage=usage,
            )
        return await _ask_selector(
            current(),
            model_clients,
            opening,
            agent,
            subagent,
            model,
            material.messages,
            material.selectable,
            usage=usage,
        )

    async def screen_seam(
        agent: str,
        subagent: str,
        model: str,
        material: DecisionMaterial,
    ) -> str:
        """The recall screen: an injected screener or the real call."""
        if injected_screen is not None:
            return await injected_screen(
                agent, subagent, model, material.messages
            )
        return await _ask_screen(
            current(),
            model_clients,
            opening,
            agent,
            subagent,
            model,
            material.messages,
        )

    async def services_for(
        *,
        agent: str,
        subagent: str,
        store: Any | None = None,
        model: str = "",
        prompt_window: int = 0,
        context_tokens: int = 0,
    ) -> StoreServices:
        """What a kind's store-side runtime is handed for one call.

        The plugin owns the store, the model transport and the embedder
        connections; the runtime owns the pipeline.  The config is read per
        call (`current`), because one daemon serves every home.
        """
        config_now = current()
        trace = config_now.context_config.trace
        trace_root = config_now.context_config.trace_root(home())

        async def trace_event(event: dict[str, Any]) -> None:
            await write_trace(trace, trace_root, event)

        async def rerank(
            query: str, documents: list[str], top_n: int
        ) -> list[tuple[int, float]] | None:
            return await embedding_for().rerank(query, documents, top_n=top_n)

        return StoreServices(
            policy=config_now.messages_policy,
            store=store,
            agent=agent,
            subagent=subagent,
            model=model,
            prompt_window=prompt_window,
            context_tokens=context_tokens,
            ask=ask_seam,
            select=select_seam,
            screen=screen_seam,
            embedder=embedding_of_call,
            rerank=rerank,
            trace=trace_event,
            tracing=trace.enabled,
            logger=logger,
        )

    def kind_mismatch(stored_kind: str, running_kind: str) -> ToolError:
        """The refusal for a live context written by another policy kind."""
        return ToolError(
            f"this conversation's live context was written by policy kind "
            f"{stored_kind!r} and this server runs {running_kind!r}: switch "
            f"context.yaml back to {stored_kind!r}, or delete its turn store "
            f"(agents/**/turns.db) and restart"
        )

    async def checked_context(
        store: Any | None, policy: MessagesPolicy
    ) -> Any | None:
        """The store's persisted live state, refused when another kind wrote it."""
        if store is None:
            return None
        stored = await off_loop(store.context)
        if stored is not None and stored.kind != policy.kind:
            raise kind_mismatch(stored.kind, policy.kind)
        return stored

    def _strict_records(store: Any, turn_ids: list[int]) -> list[Any]:
        """Those rows, with a missing or damaged one as the tool's error."""
        try:
            return store.turns_by_ids(turn_ids)
        except (MissingTurns, UnreadableTurns) as exc:
            raise ToolError(str(exc)) from None

    @mcp.tool
    async def remember(
        agent: str,
        messages: list[dict[str, Any]],
        subagent: str = "",
        token_count: int = 0,
        context_tokens: int = 0,
        usage: dict[str, int] | None = None,
        who_helped: str = "",
        what_model: str = "",
        channel: str = "",
        summary: str = "",
        tags: str = "",
        created_at: str | None = None,
        completed_at: str | None = None,
    ) -> dict[str, Any]:
        """Persist one turn.

        A turn is one exchange: what the user said, and everything the agent did
        about it — assistant messages, tool calls and their results — in the
        order they happened.  Store it as it is; this is a record, not an
        interpretation.

        **The new turn joins the live context in the same transaction**, which is
        why this answers with its id: the caller appends that id to the list it
        is holding, and a caller that did not get one back would have to guess
        what the store had just written.

        Args:
            agent: Whose memory.  With `subagent` it names the database file, so
                conversations are isolated from each other by construction.
            messages: The whole turn, as the agent loop returned it: the user's
                message first, then every assistant message, tool call and
                result.  Store it as it is.  What the user said is in there as
                the first entry, and so is an attached image — which is the one
                thing this does not keep: the bytes become a note saying they
                were there, and the file is still named in the prompt.
            subagent: Which of that agent's conversations; empty for its own.
            token_count: What the turn cost, summed over every model call in it.
            context_tokens: The last model call's prompt plus completion — how
                large the conversation had become, which is what the next
                request resends.  A different question from `token_count`: one
                is a bill, the other is what the context window has to hold.
            usage: The bill's breakdown — `prompt_tokens`, `completion_tokens`,
                `cache_read`, `cache_creation` — as `Usage.to_wire()` spells it.
                `token_count` is its total; this is what a cache-hit ratio is
                computed from.  Omitted when the caller measured none.
            who_helped: The agent that answered.
            what_model: Which model answered, as `provider/model`.
            channel: Where the turn came in from — `tui`, or a conversation id.
                Empty when the caller has nothing to say about it.
            summary: The summary a `turn_summarize` call wrote for this turn in
                flight; the agent server captures it at the save point.
            tags: The tags from that call, comma-separated.
            created_at: When the user pressed enter.  Defaults to now, which is
                the same moment to within a hop for a caller on loopback.
            completed_at: When the assistant finished.  Defaults to now.

        Returns:
            `turn_id` of the stored turn, and the file it went into.
        """
        store = await store_of(agent, subagent)
        # **The new turn joins the live state in the save's transaction.**  The
        # state belongs to the selected kind; the kind's runtime decodes the
        # stored payload, appends the turn and encodes the next state.
        policy = current().messages_policy
        runtime = kind_runtime(policy)

        def extend(payload: Any, turn_id: int, saved: list[dict[str, Any]]) -> Any:
            state = runtime.decode_state(payload)
            runtime.on_turn_saved(state, turn_id, saved)
            return runtime.encode_state(state)

        turn_id = await store.save_turn(
            messages=messages,
            embedder=await embedding_of_call(),
            token_count=token_count,
            context_tokens=context_tokens,
            usage=Usage.from_wire(usage) if usage is not None else None,
            who_helped=who_helped,
            what_model=what_model,
            channel=channel,
            summary=summary,
            tags=tags,
            created_at=created_at,
            completed_at=completed_at,
            live=LiveAppend(kind=policy.kind, extend=extend),
        )
        logger.info("stored turn %s for %s", turn_id, describe((agent, subagent)))
        return {"turn_id": turn_id, "database": str(store.path)}

    def _caller(ctx: Context) -> tuple[str, str]:
        """Whose memory a model's call is about — read from the request.

        **There is no `agent` argument, and that is the whole point.**  A model
        that could name a database could read somebody else's memory, and the
        only thing standing between it and that would be a sentence in its own
        system prompt — which is an instruction, not a boundary.  The
        conversation is a fact the caller's side holds (`slife2.clients.toolclient`
        attaches it to the call) and this side reads; the model neither sees it
        nor can write it.

        Raises:
            ToolError: If the call arrived without one.  Every real caller is
                the hub, which forwards what the agent gave it, so this is a
                caller that reached this server directly — a test, or a plugin
                that is not the agent — and it is better told than quietly served
                whatever it named.

        **The refusal is the house sentence with this plugin's own `why`**, which
        is the hole `slife2.libs.plugin.audience.unaddressed` leaves for exactly
        this case: the situation is the shared one — a call that did not say
        whose it is, on a process that serves everybody — but the *reason* is
        this plugin's, because the road that always supplies an identity is the
        hub, and a reader who is told so knows where to look.
        """
        return conversation_reader(
            "memory to read",
            "the memory",
            why="it is reached through the toolhub, which forwards the "
            "caller's identity (`slife2.libs.plugin.audience`)",
        )(ctx)

    # This docstring is the model's description, so it says what the tool
    # answers and nothing about why it is shaped this way.  The two arguments
    # that reasoning belongs to, kept here instead: **a bound narrows what you
    # see and never decides it** — a default window would hide turns with
    # nothing saying they were hidden, which is the one thing a browse must not
    # do — and **there is no argument naming whose memory to read**, because a
    # model that could name one could read somebody else's.
    @mcp.tool(meta=FOR_THE_MODEL)
    async def turn_list(
        ctx: Context,
        since: str | None = None,
        until: str | None = None,
        limit: int = DEFAULT_TURN_PAGE,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Browse what was said before, newest first, one line per turn.

        Each line carries `turn_id`, when the turn was, and what was asked and
        answered, both cut short. Read one whole with `turn_read`. Your own
        history: no argument names whose memory to read.

        Args:
            since: Lower bound on when the turn was written — an ISO date or
                datetime, or one of: today, yesterday, tomorrow, now,
                last|this week|month|quarter|year, or '<N> day(s)|week(s)|month(s)|year(s) ago'.
                Omit for no lower bound.
            until: Upper bound on the same grammar. A date means the whole day.
                Omit for no upper bound.
            limit: How many turns this page may hold. Omit for the default
                page; zero or less means the same.
            offset: How many turns to skip — that is how you page back.

        Returns:
            `entries` — `turn_id`, `created_at`, `user_message` and
            `assistant_message` per turn — and `total`, how many turns match the
            filters, so `offset + len(entries) < total` says whether more remain.
        """
        # `read_store_for` and not `store_of`: reading history needs the turn
        # table and nothing else, so it must not need an embedding model.  A
        # browse that failed because the embeddings endpoint was down would be
        # a read coupled to a write's dependency.  Nor may it create the file:
        # a browse of a conversation that has never run is the empty page, not
        # a store this call invented (`read_store_for`).  Building the store is
        # still a blocking call — it opens the file and runs the schema — so it
        # goes off the loop like every other one here.
        agent, subagent = _caller(ctx)
        # **The window is the caller's input, so it is judged before the history
        # is.**  A spelling the grammar cannot place is refused even when the
        # conversation has never run and the page is empty — the refusal is
        # about what was asked, not about what was found.
        time_window(since, until)
        # The applied numbers are the answer's, so a caller pages by the size
        # this call actually used (`page_window`'s convention).
        size, start = page_window(limit, offset, unset=DEFAULT_TURN_PAGE, cap=MAX_PAGE)
        store = await off_loop(read_store_for, agent, subagent)
        if store is None:
            return {"entries": [], "total": 0, "limit": size, "offset": start}
        records, total = await off_loop(
            store.turns, since=since, until=until, limit=size, offset=start
        )
        return {
            "entries": [record.to_listing() for record in records],
            "total": total,
            "limit": size,
            "offset": start,
        }

    @mcp.tool(meta=FOR_THE_MODEL)
    async def turn_read(ctx: Context, turn_id: int) -> dict[str, Any]:
        """One turn in full, by the id `turn_list` gave you.

        Everything it holds, in the order it happened: what was said, every
        assistant message, the tool calls and their answers. Your own history,
        like `turn_list` — an id resolves inside it and nowhere else.

        Args:
            turn_id: The turn to read, as `turn_list` reported it.
        """
        agent, subagent = _caller(ctx)
        # `read_store_for`, for the reason `turn_list` gives: a read of one turn
        # does not need the embedding model, only the table the turn is in — and
        # a conversation that was never written has no turn to find.
        store = await off_loop(read_store_for, agent, subagent)
        record = await off_loop(store.turn, turn_id) if store is not None else None
        if record is None:
            raise ValueError(f"no turn {turn_id} in {describe((agent, subagent))}")
        if record.body_unreadable:
            # **Damage is not an empty turn.**  The row exists and its body does
            # not; returning an empty message list would read as a turn that
            # said nothing.  The id and the repair are the answer.
            raise ToolError(
                f"the stored body of turn {turn_id} in "
                f"{describe((agent, subagent))} cannot be read; repair the turn "
                f"store (restore a backup, or delete it and start afresh)"
            )
        wire = record.to_wire()
        # **The bill fields answer the operator's question, not this reader's.**
        # `token_count` was the sum of every model call the turn made, each
        # carrying the conversation of its moment; `context_tokens` was that
        # conversation's final size; `usage` is the price.  A reader of this
        # turn acts on its content, and the result is bounded before it enters
        # the conversation.  `who_helped` is the same name on every row of this
        # file, so a read of that conversation gains nothing from it.
        wire.pop("token_count", None)
        wire.pop("context_tokens", None)
        wire.pop("who_helped", None)
        wire.pop("usage", None)
        return wire

    @mcp.tool(meta=FOR_THE_MODEL)
    async def turn_search(
        ctx: Context,
        keywords: list[str] | None = None,
        sentences: list[str] | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: int = 10,
        exclude_context: bool = False,
    ) -> dict[str, Any]:
        """Search your own history by what a turn was about, or by what it did.

        Words and meaning decide the answer together: `keywords` are the words
        and exact strings a turn is found by — what was asked and answered, and
        the tool calls and their results — and `sentences` are what it was
        about. A path, a command, an error string or a tool name from the record
        is therefore as searchable as the subject the turn discussed. A turn
        both find ranks first. Each hit is the one line `turn_list` gives, plus
        `similarity` — the meaning score when meaning measured the turn, `null`
        when only its words matched. Read one whole with `turn_read`.

        **A hit need not contain the keywords.**  Meaning ranks the nearest
        turns whether or not they carry them, and a low `similarity` says the
        words were not found; there is no exact-only mode, so a nonsense query
        can come back with the history's closest turns.

        The whole log is searched by default, the turns the conversation is
        already running on included; `exclude_context` leaves those out.

        Args:
            keywords: Words to look for — names, paths, an exact string. They
                rank turns that carry them first, but they are not a filter:
                when `sentences` is empty the same words are also read by
                meaning, so a hit may be a turn that does not contain them.
            sentences: What to recall, in your own words, one sentence per idea.
                Read by meaning; another sentence is another chance to be found.
            since: Lower bound on when the turn was written — an ISO date or
                datetime, or one of: today, yesterday, tomorrow, now,
                last|this week|month|quarter|year, or '<N> day(s)|week(s)|month(s)|year(s) ago'.
                Omit for no lower bound.
            until: Upper bound on the same grammar. A date means the whole day.
                Omit for no upper bound.
            limit: How many hits this page may hold.
            exclude_context: Leave the turns the conversation is already
                running on out of the answer. False by default: a turn in the
                context is still one you may want to read or name.

        Returns:
            The one search answer: `results` — `turn_id`, `created_at`,
            `user_message`, `assistant_message` and `similarity` per hit, in
            the order the search ranked them — `best` (the highest meaning
            score on the page, `null` when no hit was scored by meaning),
            `confidence` (`sure`, `weak` or `none`: how sure this page is),
            `browsed` (always false here; `turn_list` is the browse) and
            `limit` (the page size this answer was cut to).
        """
        agent, subagent = _caller(ctx)
        words = [word for word in (keywords or []) if terms(word)]
        asked = [sentence.strip() for sentence in (sentences or []) if sentence.strip()]
        if not words and not asked:
            raise ToolError(
                "turn_search needs something to look for — `keywords`, "
                "`sentences`, or `turn_list` to browse the history without one."
            )
        # **The window is the caller's input, so it is judged before the
        # history is** — `turn_list`'s rule.  Reaching the store first would
        # make a bad `since` wait behind an index sync and report that failure
        # instead of this refusal.
        time_window(since, until)
        store = await read_store_of(agent, subagent)
        if store is None:
            # A conversation that was never written has no history to search,
            # and the answer is the empty page rather than a store invented to
            # have searched it.
            return search_answer([], scores=[], worded=False, limit=page_limit(limit))
        # The store's keyword leg reads one string, and its terms are ANDed
        # either way; those same words are the meaning query when no sentence is
        # given.
        query = " ".join(words)
        # The search runs on the caller's `keyword_weight`, the same vote the
        # rebuild's recall reads: one home, one weight between the legs.
        # **The live list is the caller's choice, not the tool's rule.**  A turn
        # in the context is still history the model may want to read or name,
        # so it is included unless `exclude_context` asks otherwise; only the
        # rebuild's recall treats "in hand" as "not missing" (`_recall_into`).
        live: list[int] = []
        if exclude_context:
            policy_now = current().messages_policy
            stored = await checked_context(store, policy_now)
            if stored is not None:
                runtime = kind_runtime(policy_now)
                live = runtime.state_turns(runtime.decode_state(stored.state))
        ranked = (
            await store.recall(
                query=query,
                sentences=asked,
                embedder=await embedding_of_call(),
                since=since,
                until=until,
                limit=limit,
                exclude=live,
                keyword_weight=current().messages_policy.settings.keyword_weight,
            )
        )[: page_limit(limit)]
        records = {
            record.turn_id: record
            for record in await off_loop(
                _strict_records, store, [turn_id for turn_id, _ in ranked]
            )
        }
        entries: list[dict[str, Any]] = []
        for turn_id, similarity in ranked:
            record = records.get(turn_id)
            if record is None:
                continue
            entry = record.to_listing()
            entry["similarity"] = similarity
            entries.append(entry)
        # **Word evidence comes from the keyword leg, not from a missing
        # score.**  A hit found by both legs carries the meaning score, so a
        # page whose every hit really does contain the words has no `None`
        # similarity — and reporting `confidence: none` for an exact match
        # hides the one certain fact the page has.  The page's own ids are what
        # is asked about: evidence outside the page is not evidence about it.
        worded = bool(
            words
            and await off_loop(
                store.matched_words,
                query,
                [entry["turn_id"] for entry in entries],
            )
        )
        return search_answer(
            entries,
            scores=[entry["similarity"] for entry in entries],
            worded=worded,
            limit=page_limit(limit),
        )

    @mcp.tool(name=TURN_SUMMARIZE, meta=FOR_THE_MODEL)
    async def turn_summarize(
        ctx: Context,
        turn_id: int | None = None,
        summary: str | None = None,
        tags: str | None = None,
    ) -> dict[str, Any]:
        """Write a summary and tags for a turn, so a keyword search can find it.

        A summary is one or two sentences about what the turn was about; tags
        are comma-separated words. Either or both. They join what a search by
        words reads, so the turn can be found by words it never said.

        Omit `turn_id` to annotate the turn being run: the annotation is
        captured now and written when this turn is saved. With a `turn_id`, an
        earlier turn is annotated at once.

        Args:
            turn_id: The turn to annotate; omit for the turn being run.
            summary: What the turn was about, in a sentence or two.
            tags: Comma-separated words to file it under.

        Returns:
            `status` — `captured` for the turn being run, `updated` for one
            written now — and `turn_id`, which is `null` for a captured one.
        """
        agent, subagent = _caller(ctx)
        # **`None` means "not named", `""` means "clear this field".**  The
        # coercion to `""` made a tags-only call an explicit clear of the
        # summary (and the reverse), because the store reads `None` as "keep
        # what is there" — the documented rule the tool was erasing.
        summary = None if summary is None else summary.strip()
        tags = None if tags is None else tags.strip()
        if not summary and not tags:
            raise ToolError(f"{TURN_SUMMARIZE} needs a summary and/or tags")
        if turn_id is None:
            return {
                "status": "captured",
                "turn_id": None,
                "message": (
                    "annotation captured for the current turn — written when "
                    "this turn is saved"
                ),
            }
        store = await off_loop(store_for, agent, subagent)
        changed = await off_loop(
            store.update_summary, turn_id, summary=summary, tags=tags
        )
        if not changed:
            raise ToolError(f"no turn {turn_id} in {describe((agent, subagent))}")
        logger.info("summarized turn %s for %s", turn_id, describe((agent, subagent)))
        return {"status": "updated", "turn_id": turn_id}

    # --- the two decisions ---------------------------------------------------
    #
    #  Harness RPCs, unmarked, and the caller is the agent server (or a direct
    #  RPC caller).  They carry the conversation id as an ordinary argument
    #  rather than in `_meta`: the agent server already knows whose conversation
    #  it is running, unlike a model's own read above.  The selected kind's
    #  runtime owns what each endpoint computes; this block owns the store
    #  lookup, the kind-mismatch refusal and the wiring.

    def _configured_prompt_window(model: str) -> int:
        """The prompt budget the config gives *model*: window minus `max_tokens`.

        **The fallback for a caller that names none.**  The turn-running
        callers pass the conversation's own budget (`prompt_window`), because
        that is the number the conversation was started on and an edit must not
        reach a turn already running.  A direct RPC caller — a test, a tool —
        has no conversation, and `0` asks this plugin to resolve the model's
        from the caller's home config.  The model entry states the window and
        the loader refuses an entry that does not, so this is a real number.

        **A model the config cannot resolve is a failure, not a zero.**  A
        window that cannot be *asked for* fails the rebuild — its tool result
        is the sentence the model reads, and the turn keeps the context it had
        — rather than leaving a recall to spend by retrieval width with no
        token cap (SDD Appendix C: a weaker path is not a substitute for a
        missing capability).
        """
        return int(current().resolve(model)[2].prompt_window)

    @mcp.tool
    async def restore(
        agent: str,
        messages: list[dict[str, Any]],
        subagent: str = "",
    ) -> dict[str, Any]:
        """Put a conversation back on the context it had when it last stopped.

        Called **once, when a conversation starts** — the first message under a
        key — which is the moment a process that restarted, or a loop that was
        reaped for being idle, finds out it is continuing something.

        The selected kind's runtime renders the stored state (`store_restore`);
        a state written by another kind is refused with the remedy.  A
        conversation whose context has never been recorded gets its own
        messages back unchanged, which is the honest answer for a key that is
        genuinely new.

        Args:
            agent: Whose conversation.
            messages: What the caller holds now — normally the system prompt
                alone.  Its head is preserved as the first message of the answer.
            subagent: Which of that agent's conversations; empty for its own.

        Returns:
            The kind's restore answer: `messages` (the rebuilt list), the
            stored selection, `turns` (the stored rows themselves), and the
            damage lists `missing` / `unreadable`.  **The damage is reported,
            not dropped**: the live-context caller refuses a restore with either
            list non-empty (`slife2.libs.turn.runtime`), while the window's
            transcript reader draws the rows it has and names the damage.
        """
        policy = current().messages_policy
        store = await read_store_of(agent, subagent)
        stored = await checked_context(store, policy)
        services = await services_for(agent=agent, subagent=subagent, store=store)
        return await kind_runtime(policy).store_restore(services, stored, messages)

    async def helper_select_endpoint(
        agent: str,
        messages: list[dict[str, Any]],
        subagent: str = "",
        model: str = "",
        context_tokens: int = 0,
        prompt_window: int = 0,
    ) -> dict[str, Any]:
        """Assemble the select tool's arguments for the harness's call.

        **Agent-invisible**: a `__`-prefixed helper the harness calls before its
        automatic call, never a model tool.  One forced call to the kind's
        select tool over the conversation; the answer is not parsed or checked
        here.  `arguments` is the forced call's raw argument text (`""` when
        `failure` is set) and `failure` is `""` for an answer, otherwise why the
        LLM call did not produce one — the only failure a helper has.
        """
        policy = current().messages_policy
        if prompt_window <= 0:
            prompt_window = _configured_prompt_window(model)
        services = await services_for(
            agent=agent,
            subagent=subagent,
            model=model,
            prompt_window=prompt_window,
            context_tokens=context_tokens,
        )
        return await kind_runtime(policy).store_helper(
            services, "select", messages, None
        )

    async def helper_trim_endpoint(
        agent: str,
        messages: list[dict[str, Any]],
        selectable: list[str],
        prompt_window: int,
        model: str = "",
        subagent: str = "",
        context_tokens: int = 0,
    ) -> dict[str, Any]:
        """Assemble the trim tool's arguments for the harness's call.

        **Agent-invisible**, for the select helper's reason.  The ids are the
        live view's, each message already carries its `[MESSAGE:{"id": …}]`,
        and nothing is stored with them.  `messages` is the view — the list the
        model will run on, not the turn's record — and `selectable` names the
        ids that are candidates.
        """
        policy = current().messages_policy
        services = await services_for(
            agent=agent,
            subagent=subagent,
            model=model,
            prompt_window=prompt_window,
            context_tokens=context_tokens,
        )
        return await kind_runtime(policy).store_helper(
            services, "trim", messages, list(selectable)
        )

    for _descriptor in config.messages_policy.tools():
        if not _descriptor.helper:
            continue
        if _descriptor.role == "select":
            mcp.tool(name=_descriptor.helper)(helper_select_endpoint)
        elif _descriptor.role == "trim":
            mcp.tool(name=_descriptor.helper)(helper_trim_endpoint)

    if not tool_for(config.messages_policy, "trim").helper:

        @mcp.tool
        async def trim(
            agent: str,
            messages: list[dict[str, Any]],
            state: dict[str, Any] | None = None,
            hidden: list[str] | None = None,
            carried: int = 0,
            subagent: str = "",
            model: str = "",
            prompt_window: int = 0,
            context_tokens: int = 0,
        ) -> dict[str, Any]:
            """Run the selected kind's transient selection over the live view.

            The kind whose trim tool is parameterless asks its decision inside
            the tool body, and this is the RPC face of that decision: the live
            list, the live state and the turn's hidden set go in; the selection
            and the kind's report come back.  Nothing is persisted.
            """
            policy = current().messages_policy
            store = await store_of(agent, subagent)
            await checked_context(store, policy)
            if prompt_window <= 0:
                prompt_window = _configured_prompt_window(model)
            services = await services_for(
                agent=agent,
                subagent=subagent,
                store=store,
                model=model,
                prompt_window=prompt_window,
                context_tokens=context_tokens,
            )
            return await kind_runtime(policy).store_trim(
                services, messages, state, list(hidden or []), carried
            )

    @mcp.tool
    async def rebuild(
        agent: str,
        messages: list[dict[str, Any]],
        state: dict[str, Any] | None = None,
        subagent: str = "",
        model: str = "",
        carried: int = 0,
        publish: bool = True,
        context_tokens: int = 0,
        prompt_window: int = 0,
        selection: Any = None,
    ) -> dict[str, Any]:
        """Decide what this turn runs on: the selected kind's rebuild pipeline.

        Called from the harness tool, **after** the turn's message was
        appended — at the first boundary, or mid-turn after a cut-in.  The
        current turn has no id and is not in the live state; `carried` carries
        it back verbatim, so the selection is the historical context only.

        **The pipeline is the kind's** (`store_rebuild`): the decision call,
        the recall funnel, the screen, the new live state and the answer's
        report shape.  This endpoint owns the store lookup, the kind-mismatch
        refusal, the prompt-window fallback and the injections the selected
        definition's settings and transport need.

        Args:
            agent: Whose conversation.
            messages: The conversation as the caller holds it.  This is what
                the decision model reads — not a re-render of the stored turns,
                which would be a second opinion about what is in hand.
            state: The caller's live state payload (the kind's encoded state);
                None for a caller with no state yet.
            subagent: Which of that agent's conversations; empty for its own.
            model: Which model this conversation runs on, as `provider/model`.
            carried: How many messages at the **end** of `messages` no turn in
                the state accounts for; they are re-appended verbatim.
            publish: Whether the decision is written back to the conversation's
                live state (`False` for an agent task's private clone).
            context_tokens: The last LLM call's size, for the decision's figure.
            prompt_window: The space a request's prompt has, in tokens.
            selection: The selection to apply as it came, or None to let the
                decision model choose (a direct RPC path).
        """
        policy = current().messages_policy
        store = await store_of(agent, subagent)
        await checked_context(store, policy)
        if prompt_window <= 0:
            if not model:
                logger.info("recall_window_default_model")
            prompt_window = _configured_prompt_window(model)
        services = await services_for(
            agent=agent,
            subagent=subagent,
            store=store,
            model=model,
            prompt_window=prompt_window,
            context_tokens=context_tokens,
        )
        return await kind_runtime(policy).store_rebuild(
            services, messages, state, carried, publish, selection
        )

    return mcp


def main(argv: list[str] | None = None) -> int:
    return serve_plugin(
        argv,
        server_name=SERVER_NAME,
        config_key=CONFIG_KEY,
        build=lambda config: build_server(config, source=load_cached),
        logger=logger,
        note=lambda _config: f"turns in {agents_dir()}",
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
