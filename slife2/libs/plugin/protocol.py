"""The MCP layer every plugin shares: what it takes to be one of our servers.

**A plugin is an MCP server over Streamable HTTP — an implementation of the
protocol, not a protocol of its own.**  Nothing here adds a method, a frame or a
transport: a plugin answers the same JSON-RPC as any MCP server does, and the
`arxiv` entry under `mcp:` speaks the same wire.  Two things separate the
words.  A *plugin* is started by slife2 and shared by every instance, which is
what makes it required — the hub refuses to list anything when one is missing
(SDD §7.2) — while an entry under `mcp:` is somebody else's process that
may be slow, paid or down.  And a plugin honours the contract below, which is
the part that is ours: what follows is not the protocol, it is what this project
puts on top of it.

Every one of our servers is an MCP server — the agent loop, the hub, every
family and capability process beside them, and one process per wire protocol —
and they agree about more than they disagree about.  What they agree on lives
here rather than in whichever server was written first: how a server is
started, how it records that it is here, and the two options that are pinned
because flipping either is *silent*.

It also holds the client half of the same question — :func:`identifies`,
:func:`plugin_transport`, :func:`plugin_client` and :func:`open_server` —
because "is this server the one I think it is", "is it there at all", and
"what does it mean to be one of our servers" are the same piece of protocol
knowledge, and splitting them is how the halves drift.

Nothing here is LLM-specific.  That is the point of the module: the serving
scaffold every plugin shares does not belong inside the LLM package.

## The contract: a server keys its state by conversation key

**Every server here keys whatever per-conversation state it has by a
conversation key, and no caller carries state on a server's behalf.**  The wire
identity is the conversation id `(agent, subagent)` — which agent, and which of
that agent's conversations, empty for the one a person is watching and a name
for a worker it is running — and it travels with every call, at every hop,
including the ones that key nothing on it.  A process that outlives one home's
calls keys state by `conversation_key(agent, subagent)`:
`(home, agent, subagent)`.  The pair is the identity every server shares; the
triple is what makes it unique on a machine, so two homes' same-named agents do
not share state.

Three things follow, and each is a property the whole system has rather than a
rule each server remembers:

* **State is created when a key is first used, and a key never goes stale.**
  There is nothing to open, no handle to carry and no lifetime for a caller to
  observe, so there is no "not found" for one to handle either.  An idle sweep
  may drop the state underneath; the next call simply starts it again, and the
  caller cannot tell.
* **Isolation is the key.**  Two conversations cannot reach each other's state
  because their keys differ, not because a query remembered a `WHERE` — and
  neither can two homes' agents of one name, because the home is in that key
  too.
* **A hop is never anonymous.**  Even a server with no state to key receives the
  id, so any log line or future accounting can say whose call it served.

This is the shape SEP-2567 asks for once sessions are gone — state addressed by
an explicit argument rather than by the connection — with one deliberate
difference: the identity is a **name the caller already has**, not an opaque
handle the server minted.  An opaque handle has to be stored, and a stored
handle is one more thing that can be lost, expired, or wrong after a restart.
See SDD §3.2 for the argument and for what this costs.
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import logging
import os
import sys
from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any
from urllib.parse import urlsplit

import httpx2
from fastmcp import Client, FastMCP
from fastmcp.client.messages import MessageHandler
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.exceptions import DisabledError, NotFoundError, ToolError, ValidationError
from fastmcp.server import http as _fastmcp_http
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.utilities.json_schema import dereference_refs
from mcp import MCPError
from mcp.server.transport_security import RequestBodyLimitMiddleware
from mcp.types import INVALID_PARAMS

import slife2.helpers.logcontext as logcontext
import slife2.helpers.loglevel as loglevel
import slife2.helpers.timeouts as _T
import slife2.libs.host.config as config
from slife2 import __version__
from slife2.helpers.proactor import tolerate_reset_on_close
from slife2.libs.host.config import (
    LOOPBACK_BOUNDARY,
    Config,
    ConfigError,
    ServerSettings,
    find_config_path,
    is_loopback_host,
    load,
)
from slife2.libs.host.paths import (
    add_data_dir_argument,
    apply_data_dir,
    data_dir,
    in_home,
)
from slife2.libs.host.runtime import (
    DamagedRecord,
    ServerRecord,
    clear_record,
    pid_alive,
    process_start_token,
    read_record,
    record_lock,
    tcp_listening,
    write_record,
)
from slife2.libs.host.secrets import masked, masked_obj
from slife2.libs.plugin.audience import (
    FOREIGN_HOME,
    ConversationId,
    conversation_of,
    foreign_home,
    request_conversation,
    request_home,
    request_meta,
    turn_of,
    unaddressed,
    with_home,
    with_turn,
)
from slife2.libs.plugin.vocabulary import SURFACE_META_KEY

logger = logging.getLogger(__name__)

#: The tool a plugin serves when it holds **sources** of its own — the ones it
#: connects to on the operator's behalf, and the ones that are not tools at all.
#: The plugin answers with the whole of what it holds and the hub merges it,
#: which is what keeps one writer of the tool table, one place where "a name is a
#: row's identity" is decided, and one process holding the catalogue open.
#:
#: **A source is a name, and everything about it that is not its rows**: which
#: category it is, whether the operator switched it off, whether it is answering
#: now, what it is for, and how it is reached.  Those are the facts the hub used
#: to read off a connection of its own, and they are what `servers()` reports —
#: so the plugin that holds the connection is the one that has to say them.
#:
#: **It is not a tool for the model**, and the hub enforces what follows from
#: that rather than trusting it: only a plugin slife2 starts may declare, and the
#: category `plugin` — *the servers slife2 starts* — is refused, so that this
#: channel cannot be used to offer the model a tool the audience mark never saw.
LIST_SOURCES = "list_sources"

#: How the hub runs a tool of a source it does not hold a connection to.
#:
#: A declared source's rows are merged by the hub and its calls are run by the
#: plugin that declared it — which is what keeps the hub the only thing that
#: knows the *set*, without making it the only thing that can reach a server.
#: The far end's own tool name travels with the call (`remote_name`), and the
#: caller's identity is forwarded on through, exactly as the hub forwards it.
CALL_SOURCE = "call_source"

#: The three source names the *documents* are filed under — a playbook's rows,
#: a command's, and the jobs folder's code.  A source is a name and not a
#: process, so these are not the plugins' own names (`skills-server` serves,
#: `skills` is what its rows are filed under), and they are contract rather than
#: any one plugin's business for the same reason `LIST_SOURCES` is: the hub
#: merges under them, the declaring plugins write them, the family plugins that
#: hold *other* people's servers refuse a name that would collide with one, and
#: the loader refuses an `mcp:`/`rest-api:` entry under one because it would
#: shadow the document source.  **Defined in `slife2.libs.host.config`** — the
#: loader cannot import this module (this one imports it) — and re-exported here
#: so every caller still has one spelling.
SKILLS_SOURCE = config.SKILLS_SOURCE
CLI_SOURCE = config.CLI_SOURCE
JOB_SOURCE = config.JOB_SOURCE


def describe(conversation: ConversationId) -> str:
    """A conversation id as one readable token, for a log line.

    **The trace's spelling, not a second one.**  `slife2.helpers.logcontext.describe`
    writes the prefix every log record inside a turn carries; message subjects
    and the a2a lines go through this function, and the two used to be copies —
    a change to how a conversation is named for logs could move one surface and
    not the other.

    `jack` rather than `jack/` for an agent's own conversation, because that is
    what a person calls it — and the worker form keeps the slash, so the two are
    never confusable in a log.
    """
    return logcontext.describe(*conversation)


def close_names(name: str, known: Iterable[str], *, limit: int = 3) -> list[str]:
    """The names close to *name* — a misspelling, not an absence.

    **Case is folded, the original spelling is returned**, because the original
    is the name to call.  `difflib`'s ratio is the tool for the question: a
    dropped or swapped character is a high ratio, an unrelated name is not.
    """
    lookup: dict[str, str] = {}
    for one in known:
        if one:
            lookup.setdefault(one.casefold(), one)
    matches = difflib.get_close_matches(
        name.casefold(), list(lookup), n=limit, cutoff=0.6
    )
    return [lookup[one] for one in matches]


def unknown_name(
    close: Sequence[str],
    *,
    missing: str,
    finder: str,
    absent: str,
) -> str:
    """A missing name, told apart from a misspelling — and what to do next.

    **A reader cannot tell a typo from a capability that is not installed**, and
    the two have different next steps: a typo is corrected from the suggestion;
    an absence is investigated (which sources are answering, whether the entry
    is configured, what is installed).  A hint that only says "search" makes
    the reader search again to discover which case it is, which is the same
    sentence for two different problems.

    `missing` is the family's own phrase for the miss (`unknown tool 'x'`,
    `no job called 'x'`); `close` is `close_names`' answer, and empty means
    nothing close was found — the sentence says so rather than leaving the
    reader to infer it.  `finder` is the next step, and `absent` says where the
    search for a close name happened (`in the catalogue`, `installed`).
    """
    if close:
        suggestions = ", ".join(repr(one) for one in close)
        return f"{missing} — did you mean {suggestions}? {finder}"
    return (
        f"{missing}, and nothing close is {absent} — it may not be installed or "
        f"configured. {finder}"
    )


def conversation_reader(
    what: str, own: str, *, why: str = ""
) -> Callable[[Any], ConversationId]:
    """The `conversation_of(ctx)` a plugin binds its own refusal words to: the pair.

    **The raising idiom in its full form, and what :func:`agent_reader` is made
    from.**  A tool that needs only the agent asks the agent question; one that
    resolves a store or a directory against both halves — the cabinet, and the
    directory media writes into — asks this and gets `(agent, subagent)`.  Both
    read the same `_meta` (`slife2.libs.plugin.audience.conversation_of`) and
    refuse with the same sentence (`slife2.libs.plugin.audience.unaddressed`),
    so the two shapes differ by what they return and nothing else.

    **A factory rather than a function**, for the reason `agent_reader` states:
    every caller already had a one-argument `conversation_of(ctx)` it called
    from a dozen tool bodies, and the words are the only part that varies.

    **The condition is `None` *or* an empty agent**, and both halves matter: a
    call with no `_meta` at all and a call whose `_meta` names nobody are the
    same situation to a server that has to know whose state it is looking at,
    and `conversation_of` already answers `None` for the second.
    """

    def conversation_of(ctx: Any) -> ConversationId:
        """The conversation this call is for, refused rather than guessed."""
        found = request_conversation(ctx)
        if found is None or not found[0]:
            raise ToolError(unaddressed(what, own, why=why))
        return found

    return conversation_of


def agent_reader(what: str, own: str, *, why: str = "") -> Callable[[Any], str]:
    """The `agent_of(ctx)` a plugin binds its own refusal words to.

    **A factory rather than a function, because every caller already has the
    call shape it wants.**  Two plugins call the result `agent_of(ctx)` from a
    dozen tool bodies, so what each declares here is exactly the part that is
    its own: the two words its refusal varies by
    (`slife2.libs.plugin.audience.UNADDRESSED`), named once, at the top of the
    plugin that says them.

    That is `slife2.libs.plugin.family.FamilyWords`'s arrangement one level down: the
    sentence lives where the mechanism lives and the vocabulary lives with the
    plugin, so a wording change is one edit rather than five.

    The sentence is `slife2.libs.plugin.audience.unaddressed` either way, which is the
    half that matters, and :func:`agent_or_blank` is the question a server asks
    when the *blank* is the answer rather than the raise.  :func:`conversation_reader`
    is the pair-returning form this builds on, which is what the cabinet and
    media ask for because their state is keyed by both halves.
    """

    read = conversation_reader(what, own, why=why)

    def agent_of(ctx: Any) -> str:
        """The agent this call is for, refused rather than guessed."""
        return read(ctx)[0]

    return agent_of


def agent_or_blank(ctx: Any) -> str:
    """The agent a call is for, or `""` when the call did not say.

    **The second of the two idioms, and each has one caller.**  Every
    model-facing tool *raises* now — a refusal is a `ToolError`, so that the
    call's status and its text agree (`SDD` §7.6) — which is what
    `agent_reader` and `conversation_reader` build and what the mesh, the context
    store, the task server, the schedule, the cabinet and media use.  This is
    the other shape: a plugin that asks the question in a
    *class* whose tool bodies decide what to do with the blank, which is the
    login's (`slife2.plugins.wechat.server.Wechat.who`), and whose `unaddressed`
    method exists so the wording stays with the class that owns it.

    **`""` and not `None`**, because both callers ask `if not agent:` and an
    empty name is what a server that keys nothing on it can act on.  `None`
    would say "no answer" where the answer being *nobody* is the fact.
    """
    found = request_conversation(ctx)
    return found[0] if found else ""


class TraceMiddleware(Middleware):
    """Name the conversation and turn a tool call serves, for every line it writes.

    **The conversation is in the arguments, or in `_meta`.**  A management tool
    takes `agent` and most take `subagent`; a model-facing tool carries its
    conversation in `_meta` instead (`conversation_reader`), so arguments are
    read first and `_meta` answers when they name nobody.  A call that names
    neither anywhere (`now`, a catalogue read) is about the machine and keeps
    whatever trace its caller set (`slife2.helpers.logcontext.tracing`).  The
    a2a send tools are the one place `agent` is the *recipient* rather than the
    caller: their lines are about the message to that agent, which is the
    question a reader of those lines is asking — and arguments-first keeps it
    that way.

    **The turn is in `_meta`.**  One process serves every turn of every
    conversation, so a call cannot infer the turn from its connection, and it is
    not something a model writes — the caller's harness attaches it
    (`slife2.libs.plugin.audience.TURN`).  Reading it here puts it on the same
    records as the conversation, which is what joins one turn's lines across
    processes (`slife2.helpers.logcontext`).

    Registered outermost in `house_server`, so the conversation is in hand
    before the masking middleware rebuilds the tool list and before the handler
    writes any line — and so any failure the middleware itself reports on the
    way out still names whose call broke.
    """

    async def on_call_tool(self, context, call_next):
        # **`context.message` is the params object, not the request wrapper** —
        # FastMCP hands middleware the `CallToolRequestParams` for a tool call,
        # so the name and the arguments are fields on it and `.params` is
        # `None`.  The fallback to `message` reads both spellings, because a
        # FastMCP release that hands the wrapper over should not turn every
        # conversation back into `""` silently.
        message = getattr(context, "message", None)
        params = getattr(message, "params", None) or message
        arguments = getattr(params, "arguments", None)
        agent = subagent = ""
        if isinstance(arguments, dict):
            agent = str(arguments.get("agent") or "")
            subagent = str(arguments.get("subagent") or "")
        meta = request_meta(getattr(context, "fastmcp_context", None))
        if not agent:
            named = conversation_of(meta)
            if named is not None:
                agent, subagent = named
        with logcontext.tracing(agent, subagent), logcontext.turning(turn_of(meta)):
            return await call_next(context)


class MaskingMiddleware(Middleware):
    """Show resolved credentials in their masked form wherever a server hands
    them out.

    A tool's result, its description, and a refusal are the three surfaces a
    model reads.  A credential this process resolved must not be there in the
    clear, so the rule is applied here — once, to every server `house_server`
    builds — rather than left to each tool remembering.  The log formatter
    applies the same mask to every line.

    **The exception keeps its kind, so the protocol can tell them apart.**
    An `MCPError` (notably `-32021` MissingRequiredClientCapability) is a
    JSON-RPC error with a code, and FastMCP's `ValidationError` is a tool
    result with `isError`; flattening either into `ToolError` would change
    what the client receives.  An unknown or disabled tool is the spec's
    protocol error `-32602`.  Only an unexpected exception becomes a
    `ToolError`.
    """

    async def on_call_tool(self, context, call_next):
        try:
            result = await call_next(context)
        except ToolError as exc:
            raise ToolError(masked(str(exc))) from exc
        except MCPError as exc:
            # A protocol error is a JSON-RPC error with a code the client acts
            # on; keep the code and mask only the text and data.
            raise MCPError(
                code=exc.code,
                message=masked(exc.message),
                data=masked_obj(exc.data),
            ) from exc
        except (NotFoundError, DisabledError) as exc:
            # An unknown tool is a protocol error (MCP 2026-07-28 tools:
            # unknown tool -> -32602), not a tool result with `isError`.
            raise MCPError(code=INVALID_PARAMS, message=masked(str(exc))) from exc
        except ValidationError as exc:
            raise ValidationError(masked(str(exc)), log_level=exc.log_level) from exc
        except Exception as exc:  # noqa: BLE001 — the text is leaving the process
            # FastMCP would fold this into a ToolError carrying the exception's
            # own words; the traceback is logged here so it is not lost, and the
            # answer the caller reads is the same failure with the key masked.
            # **The name is the line's other half**: the trace prefix says whose
            # conversation, and this says which tool in it — a traceback without
            # either is an error report nobody can place.
            message = getattr(context, "message", None)
            params = getattr(message, "params", None) or message
            logging.getLogger(__name__).error(
                "tool call failed name=%s",
                getattr(params, "name", "") or "(unknown)",
                exc_info=True,
            )
            raise ToolError(masked(f"{type(exc).__name__}: {exc}")) from exc
        return _masked_result(result)

    async def on_list_tools(self, context, call_next):
        return [_masked_tool(tool) for tool in await call_next(context)]


def _masked_result(result: Any) -> Any:
    """A tool result with every string in it masked."""
    updates: dict[str, Any] = {}
    content = getattr(result, "content", None)
    if content is not None:
        updates["content"] = [
            block.model_copy(update={"text": masked(block.text)})
            if isinstance(getattr(block, "text", None), str)
            else block
            for block in content
        ]
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        updates["structured_content"] = masked_obj(structured)
    meta = getattr(result, "meta", None)
    if meta is not None:
        updates["meta"] = _masked_meta(meta)
    return result.model_copy(update=updates) if updates else result


def _masked_meta(meta: Any) -> Any:
    """Mask a result's meta, except an opaque surface envelope.

    **A surface is UI data, not a credential.**  Scanning it would rewrite a
    form field named `token` or `key` — the user would type a value, read a mask,
    and submit the placeholder.  The key is ours; the value is the renderer's,
    and the tool that produced it is trusted exactly as its content is.
    """
    if not isinstance(meta, dict):
        return masked_obj(meta)
    return {
        key: value if key == SURFACE_META_KEY else masked_obj(value)
        for key, value in meta.items()
    }


def _masked_tool(tool: Any) -> Any:
    """A tool definition with its human-readable fields masked.

    `name` is among them: a server that put a credential in a tool name would
    otherwise hand the model the name.  A name that changes is a tool the model
    cannot call, which is the safe half of that trade.
    """
    updates: dict[str, Any] = {}
    for field in ("name", "title", "description"):
        value = getattr(tool, field, None)
        if isinstance(value, str):
            updates[field] = masked(value)
    for field in ("parameters", "output_schema", "tags", "meta", "task_config", "auth"):
        value = getattr(tool, field, None)
        if value is not None:
            updates[field] = masked_obj(value)
    return tool.model_copy(update=updates) if updates else tool


def _has_ref(value: Any) -> bool:
    if isinstance(value, dict):
        return "$ref" in value or any(_has_ref(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_ref(item) for item in value)
    return False


class _DereferenceGenerated(Middleware):
    """Inline `$ref` in generated schemas, preserving authored schemas as written.

    FastMCP's own ``dereference_schemas`` middleware rewrites every schema with
    `$defs`/`$ref`, which strips `$defs` and `$anchor` from an authored JSON
    Schema 2020-12 schema — vocabulary MCP 2026-07-28 (SEP-2106) requires to
    survive `tools/list`.  Pydantic-generated schemas (our tools) carry no
    explicit `$schema` and are inlined so model providers that do not resolve
    `$ref` still see every constraint; an authored schema declaring its dialect
    is passed through untouched.
    """

    async def on_list_tools(self, context, call_next):
        tools = await call_next(context)
        return [_dereference_generated(tool) for tool in tools]


def _dereference_generated(tool: Any) -> Any:
    updates: dict[str, Any] = {}
    for field in ("parameters", "output_schema"):
        schema = getattr(tool, field, None)
        if (
            isinstance(schema, dict)
            and "$schema" not in schema
            and ("$defs" in schema or _has_ref(schema))
        ):
            updates[field] = dereference_refs(schema)
    return tool.model_copy(update=updates) if updates else tool


def house_server(
    name: str,
    *,
    instructions: str = "",
    lifespan: Callable[[FastMCP], AbstractAsyncContextManager[dict[str, object]]]
    | None = None,
) -> FastMCP:
    """A FastMCP server with this project's conventions applied.

    Three conventions are constructor options, and they are worth stating rather
    than defaulting:

    * ``mask_error_details=False`` — FastMCP's default replaces an exception's
      message with a generic one.  Every server here listens on loopback and
      serves its own operator, so the detail is worth more than the tidiness:
      "model not found" and "the API key did not resolve" are the two things a
      user actually has to act on, and both arrive as exceptions.
    * ``version=__version__`` — the build this server came from.  The
      handshake's ``server_info.version`` is what :func:`identifies` compares
      before a client believes a server is one of ours, and FastMCP's own
      default is *its* version, which is the same for every build of this
      system and says nothing about the tool signatures behind the name.
    * ``dereference_schemas=False`` plus ``_DereferenceGenerated`` — FastMCP's
      own dereferencing inlines `$ref` in every schema and drops `$defs`, which
      strips an authored JSON Schema 2020-12 schema of `$defs`/`$anchor`
      (SEP-2106 requires them to survive `tools/list`).  Here only generated
      schemas — those with no explicit ``$schema`` — are inlined, so their
      constraints stay visible to model providers that do not resolve `$ref`;
      an authored schema is sent as written.

    ``stateless_http`` and ``json_response`` are *not* here: they are
    ``mcp.run(...)`` options rather than constructor options, and :func:`serve`
    is where they are pinned.

    `instructions` is the MCP field for global, always-read guidance.  Keep it
    short and do not restate what the tools' own descriptions already say —
    which, as the spec's guidance puts it, is why no instructions is better than
    poorly written ones.

    **`ServeTheCallersHome` is applied here rather than in `serve`**, and that is
    the difference between a convention and a thing every process happens to do:
    what it decides is which home's files a call is about, which is a property of
    the *server* rather than of the transport it ends up on.  Registered here,
    every plugin has it by construction — a server built for a test over the
    in-memory transport included, since a test that hands a config in and a call
    that names a home are the two halves of the same rule.
    """
    mcp: FastMCP = FastMCP(
        name,
        instructions=instructions or None,
        version=__version__,
        lifespan=lifespan,
        mask_error_details=False,
        dereference_schemas=False,
    )
    # **Order is the masking rule, because FastMCP wraps `reversed(middleware)`
    # and the first added is therefore the outermost.**  `TraceMiddleware` is
    # first because every line written below it — including the failure the
    # masker logs — should name the conversation.  `MaskingMiddleware` has to
    # see the finished tool list.  `ServeTheCallersHome` stays outside the tool
    # body in either position (it hooks `on_message`, the outer pass), so the
    # trace and the masker can precede it without changing which home a call
    # sees.
    mcp.add_middleware(TraceMiddleware())
    mcp.add_middleware(MaskingMiddleware())
    mcp.add_middleware(ServeTheCallersHome())
    mcp.add_middleware(_DereferenceGenerated())
    return mcp


async def identifies(client: Client, expected_name: str, *, fallback_tool: str) -> bool:
    """Whether a connected client is talking to the server we meant.

    The first check reads the identity the server advertised during the
    handshake.  **It costs nothing**: the client performs `server/discover` as
    part of connecting (it is a MUST-implement method in the 2026-07-28
    revision), so a name is already in hand by the time anyone can ask.  Measured
    here against the installed client, `Client.server_info` is populated from the
    `DiscoverResult`, and the name is the one passed to `FastMCP(...)`.

    **The name is the identity; the build is not.**  A server from another build
    advertises the same name, and whether its tool surface fits this caller is a
    question only the call that uses it can answer — two builds can be
    compatible, and refusing at the handshake would turn that into a stop.
    `status` reports the build each daemon wrote down, so the operator can see
    what is answering.

    The fallback exists because the name is not guaranteed.  A client pinned to
    an exact modern protocol version gets a *synthesized* identity with an empty
    name, and a server from another implementation may report none at all — so
    when there is no name to compare, this falls back to asking whether the
    expected tool is present.  That check is weaker, and it is the second
    opinion rather than the identity test.

    Note what neither check is: a *liveness* probe in the sense the removed
    protocol-level `ping` was.  The spec names no replacement for `ping`, so
    this is a choice rather than an instruction — and it earns its place by
    catching a URL pointed at the wrong MCP server, which a bare connection test
    waves through and which would otherwise fail in the middle of a turn.
    """
    info = client.server_info
    if info is not None and info.name:
        return info.name == expected_name

    logger.info(
        "the server for %r reports no name; checking for its %r tool instead",
        expected_name,
        fallback_tool,
    )
    names = {tool.name for tool in await client.list_tools()}
    return fallback_tool in names


def plugin_transport(url: str) -> StreamableHttpTransport:
    """One connection to one of *our* servers, with no bound on a single event.

    **The 1 MiB ceiling on an SSE event is not ours to apply.**  It is the MCP
    SDK's default (`mcp.client.streamable_http.DEFAULT_MAX_SSE_EVENT_SIZE`), the
    *client* enforces it, and what it is for is keeping a peer from making this
    process buffer an unbounded message — which is exactly the right guard for a
    server nobody here started, and no guard at all on loopback to a daemon we
    did.  So `slife2.clients.gateway`, which dials the entries under `mcp:` and
    `rest-api:`, keeps it; every hop through this transport — `open_server`'s
    per-call client and the hub's held plugin upstreams — does not.
    That split is the point of this setting rather than a global one: the
    question is *who is on the other end*, and the two paths are the two answers.

    **And this system needs it off.**  Whole conversations travel in single
    messages here by design — `rebuild` sends the context a turn runs on,
    `remember` sends a turn, `transcript` sends a conversation to a screen — so
    1 MiB is a ceiling on how long a conversation may be.  A conversation can
    reach it: `send_message` fails with "Server-sent event exceeded the 1048576
    byte limit".

    `None` rather than a large number, because a number is the same wall further
    away and there is no size at which one of our own conversations is too big.
    What is given up is the *reporting*: an overrun is now the machine's memory
    instead of a named `SSEError`.  That is the trade, and it is only acceptable
    because the peer is a process this system started.
    """
    return StreamableHttpTransport(
        url,
        max_sse_event_size=None,
        httpx_client_factory=_ours_http_client,
    )


def _ours_http_client(
    headers: dict[str, str] | None = None,
    timeout: httpx2.Timeout | None = None,
    auth: httpx2.Auth | None = None,
    **_: Any,
) -> httpx2.AsyncClient:
    """The HTTP client behind :func:`plugin_transport`: this hop's own clocks.

    **No HTTP read timeout.**  A read timeout on a POST closes the whole
    session, while the session enforces the request deadline itself
    (`Client(timeout=…)` becomes the session's `read_timeout_seconds`, and a
    per-call timeout overrides it).  `timeout` is accepted for the factory
    signature and deliberately ignored: it carries httpx's 30 s connect, not
    this system's bound.  FastMCP 4.2.10's transport leaves `read` unset for
    the same reason.

    Write and pool are unbounded as well: a bound here applies to *every*
    message that crosses this socket, so a tool that takes twenty minutes (a
    render) is a tool doing its job, not a link to give up on.  Connect is not
    a duration anybody waits *through*: it is the bound that keeps a port that
    hangs instead of refusing from holding a turn open.
    """
    options: dict[str, Any] = {
        "timeout": httpx2.Timeout(
            connect=_T.timeouts.ready.connect_ours,
            read=None,
            write=None,
            pool=None,
        ),
    }
    if headers is not None:
        options["headers"] = headers
    if auth is not None:
        options["auth"] = auth
    return httpx2.AsyncClient(**options)


class Peer(Client):
    """A connection to one of our own servers, which says which home and turn it
    is for.

    Every call this makes carries the ambient home
    (`slife2.libs.plugin.audience.with_home`), which is the other half of
    `ServeTheCallersHome`: a server is told a home by the call it is answering,
    and it has to pass that on, or the second hop of every chain — the context
    store a turn is remembered in, the cabinet a tool result is saved to, the hub
    a tool is routed through — would resolve the files in its own directory.

    **And the ambient turn** (`slife2.helpers.logcontext.current_turn`), which
    is the second thing a call says beside its arguments.  The far end prints it
    on every line it writes, so one turn's hops share a value a reader can grep;
    a call made outside any turn carries none and changes nothing.

    A subclass rather than a wrapper, so that the call sites that hold one of
    these are unchanged and still typed as a `Client`: what changed is what a
    call says, not what a client is.
    """

    async def call_tool(  # type: ignore[override]
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        meta: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        return await super().call_tool(
            name,
            arguments,
            meta=with_turn(with_home(meta), logcontext.current_turn()),
            **kwargs,
        )


def plugin_client(
    transport: Any,
    handler: MessageHandler | None = None,
    *,
    timeout: float | None = None,
) -> Client:
    """The one client every connection to one of *our* servers is built from.

    Both the per-call `open_server` client and the toolhub's held
    `gateway.Connection` for an upstream plugin come through here: the same
    `Peer` (meta injection), the same modern-capable `mode="auto"` protocol
    negotiation, the same `connect_ours` handshake bound, and — when the
    transport is the real one — the same `plugin_transport` HTTP clocks and
    no SSE ceiling.  `handler` is the message handler a held connection needs
    (`gateway.Watching`); `timeout` is `open_server`'s optional default
    per-request deadline, while a held connection leaves the bound to the
    caller that awaits each call.
    """
    return Peer(
        transport,
        message_handler=handler,
        init_timeout=_T.timeouts.ready.connect_ours,
        timeout=timeout,
    )


async def identity_mismatch(
    client: Client, expected_name: str, fallback_tool: str
) -> str:
    """`""` when *client* reached *expected_name*, else what it reached.

    The one identity test for both connection paths, so a hub upstream and a
    per-call peer refuse the same wrong server with the same sentence.
    """
    if await identifies(client, expected_name, fallback_tool=fallback_tool):
        return ""
    names = sorted(tool.name for tool in await client.list_tools())
    return f"not {expected_name} (tools: {names or 'none'})"


async def open_server(
    url: str,
    *,
    name: str = "",
    fallback_tool: str = "",
    timeout: float | None = None,
) -> Client:
    """Connect to one of our servers, or raise naming what could not be reached.

    **A server here is either there, or the system has come apart.**  `slife2`
    starts every plugin together and refuses to start at all if one of them
    will not come up — before it draws anything, so the failure is two lines
    rather than a terminal that can never connect.  A peer that goes missing
    later is the same situation arriving late, and it takes the same answer:
    fail where it is used, rather than run on quietly with a piece gone.

    That convention lives here, in one function, because it had four
    implementations and one of them was its own opposite.  The LLM backend and
    the TUI each connected and probed and raised; the agent server's turn-store
    client swallowed the failure and latched itself off, so that the same
    situation was fatal at startup and silent at runtime.

    `name` is the MCP name the server should be advertising.  Empty skips the
    check, which is what a caller that does not know it wants — a test, or a URL
    nobody configured.  :func:`identifies` explains why the handshake's own
    identity is asked first and the tool list second.

    **A server from another build is not refused.**  The name is the identity;
    the build is reported by `status`, and a tool surface that differs fails at
    the call that uses it rather than at the handshake.

    The client is *not* closed on success; the caller owns its lifetime, and
    :func:`close_server` is the other half of this pair.
    """
    # Ask the port before asking the protocol.  A refused TCP connect comes back
    # at once, where building an MCP client against nothing spends a couple of
    # seconds inside the transport's own retries — measured here at 0.27s
    # against 2.29s.  Any missing peer fails the turn, so the gate is worth it
    # for all of them, and it costs a quarter of a second only when something
    # is genuinely wrong.
    parts = urlsplit(url)
    if parts.hostname and parts.port:
        listening = tcp_listening(parts.hostname, parts.port)
        if listening is False:
            raise ConnectionError(
                f"{url}: nothing is listening on {parts.hostname}:{parts.port}"
            )
        if listening is None:
            # The probe could not be made — the name did not resolve, so it never
            # asked the question.  "nothing is listening" here would state as
            # fact what the check did not find, so the failure is named as
            # itself (SDD Appendix C).
            raise ConnectionError(
                f"{url}: cannot tell whether anything is listening on "
                f"{parts.hostname}:{parts.port} — the address did not resolve"
            )

    client: Client = plugin_client(plugin_transport(str(url)), timeout=timeout)
    try:
        await client.__aenter__()
        if name and (mismatch := await identity_mismatch(client, name, fallback_tool)):
            raise ConnectionError(mismatch)
    except asyncio.CancelledError:
        # **A cancellation is a `BaseException`, so it walks straight past the
        # `except Exception` below.**  This function is awaited inside tasks that
        # a person cancels — Esc, `asyncio.wait_for`, a turn given up on — and a
        # cancellation during `__aenter__` would otherwise skip the close
        # entirely, leaving a half-entered client holding an open HTTP connection
        # or a spawned stdio child for the GC.  `slife2.clients.gateway.Connection` gets
        # this right on its own connect path; this is the same branch.
        await close_server(client)
        raise
    except Exception as exc:
        # Closed on the way out because there is no client to hand back, and a
        # half-open one would hold a connection nobody owns.
        await close_server(client)
        raise ConnectionError(f"{url}: {exc}") from exc
    return client


async def close_server(client: Client) -> None:
    """Let go of a client nobody is keeping — the close that must not raise.

    Two callers, and one copy of the three lines they share: a caller that has
    finished with a client `open_server` handed back, and `open_server` itself
    for a client it could not hand back — a connection that was not the server we
    meant, or an enter a cancellation interrupted.

    Suppressed, because every one of those is a way out: a shutdown, an error
    path, a cancellation.  A transport that is already gone has nothing left to
    fail at, and a close that raises would replace whatever the caller was
    actually doing with a message about the shutdown.  `CancelledError` is a
    `BaseException` and so is deliberately not suppressed here — a cancel that
    arrives *during* the close must still win.

    **Not silently, though.**  A transport that repeatedly cannot close is a
    leaked child or socket, and this is the only place it would show; the debug
    line names the exception without replacing the caller's outcome.
    """
    try:
        await client.__aexit__(None, None, None)
    except Exception as exc:
        logger.debug("closing an MCP client did not tear down: %s", exc, exc_info=True)


def tool_payload(result: Any) -> dict[str, Any]:
    """The mapping one of our own tool calls answered with.

    Reads the structured payload the SDK has already deserialized, and falls
    back to the text block — which is the same JSON, since a structured result
    is also sent as text.  A server reached over a transport that kept only the
    text is still readable.

    **An answer that is not a mapping is refused.**  A tool that answered in
    prose, a scalar, or a body that will not parse is not a tool that answered
    with `{}`: reading it as empty makes a build mismatch or a damaged payload
    indistinguishable from an honest empty answer — the confident negative SDD
    Appendix C forbids — and every caller would have to remember to check.  The
    refusal is `unreadable`, so it quotes the answer and names the remedy.

    **The text block is `result.content`, and it has to be read there.**  A
    result that carried no structured content — any tool whose return the SDK
    did not wrap — arrives with `data` `None` and the JSON sitting in a text
    block, because `fastmcp.client` fills `data` from `structured_content` alone
    (`_parse_call_tool_result`).  A tool returning a scalar is wrapped by
    FastMCP, so its JSON arrives in `data` itself, which is why the loop below
    reads both.

    Here rather than in a caller, because it is about reading a *tool result*
    and this is the module that owns what being one of our servers means.  Two
    plugins hop to a peer now — the toolhub and the context plugin — and a second
    copy of this is how the two would come to disagree about the shape of an answer.
    """
    data = getattr(result, "data", None)
    if isinstance(data, dict):
        return data
    # The text blocks, and then `data` itself when it is a string — a tool
    # returning a scalar is wrapped by FastMCP, so its JSON arrives there rather
    # than in the block, and the two spellings are the same value either way.
    blocks = getattr(result, "content", None) or []
    found = [getattr(block, "text", None) for block in blocks]
    seen: Any = None
    for text in (*found, data):
        if not isinstance(text, str) or not text.strip():
            continue
        seen = text
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            raise unreadable("the far end", "answer with a mapping", text) from None
        if not isinstance(decoded, dict):
            raise unreadable("the far end", "answer with a mapping", decoded)
        return decoded
    raise unreadable("the far end", "answer with a mapping", seen)


def tool_payload_or_empty(result: Any) -> dict[str, Any]:
    """`tool_payload`, except that an answer that is not a mapping reads as `{}`.

    **The job runtime's reader.**  A job's direct `call` may reach any server's
    tool, and a tool that answers in prose (`skill_use` is the shape) is an
    answer rather than a build mismatch: `data` is empty and the caller reads
    the text blocks.  Every other hop uses `tool_payload`, which refuses.
    """
    try:
        return tool_payload(result)
    except UnreadableAnswer:
        return {}


class UnreadableAnswer(ConnectionError):
    """A peer's answer that is not the shape this build reads.

    A `ConnectionError`, because every caller that already treats a dead or
    foreign peer as one keeps working.  A *distinct* type, because the tool
    registry must not turn a harness failure into a tool result the model reads:
    "a failure is not a verdict" cuts both ways, and a hub from another build is
    not a tool that said no (SDD Appendix C).
    """


def unreadable(peer: str, what: str, payload: Any) -> UnreadableAnswer:
    """The loud failure a peer's answer that is not its shape raises, worded once.

    **One sentence rather than one per peer**, because the diagnosis is the
    valuable half: the hub's tool list, the model's `stream_chat` result, the
    context store's message list, its turn-id list, its rebuild counts and its
    turn list are all this answer, and a reader who learns it from one peer
    should recognise it from another.  What varies is only *who* was asked and
    *what* they failed to do, so those are the two arguments and the rest is
    this.

    `peer` is the far end as a reader meets it — "the toolhub", "the context
    store", "the model server" — with its article, because a sentence assembled
    from a bare name reads as a log line rather than as an explanation.  `what`
    is what it was asked for and did not give: "return a message list".

    **The last clause is the point of the sentence.**  A payload of the wrong
    shape is the only evidence there is that the far end is a *different build*
    — a daemon left over from a previous one, which `slife2 down` is the answer
    to (SDD §12.5) — so the payload is quoted rather than summarised, and the
    remedy is named.  Reading it as "no answer" instead is the confident negative
    SDD Appendix C forbids: a conversation rebuilt from an unreadable answer is
    a conversation quietly missing what the answer held.
    """
    return UnreadableAnswer(
        f"{peer} did not {what} (it said {payload!r}); a daemon from another "
        f"build does this — try `slife2 down`"
    )


def parse_serve_args(argv: list[str] | None, description: str) -> argparse.Namespace:
    """The flags every server here accepts.

    `--data-dir` comes from :mod:`slife2.libs.host.paths`, which is also where the CLI's
    own parser gets it — the flag means the same thing in both, and two copies
    of its help text is how that stops being true.

    `allow_abbrev=False` for the CLI's reason, which is the same flag's rule
    twice: `--data-d` is not a spelling of anything, and a server started by a
    process manager should fail loudly on a typo rather than come up on the
    wrong directory.
    """
    parser = argparse.ArgumentParser(
        prog=description, description=description, allow_abbrev=False
    )
    add_data_dir_argument(parser)
    parser.add_argument(
        "--host", default=None, help="override the listen address (loopback only)"
    )
    parser.add_argument("--port", default=None, type=int, help="override the port")
    parser.add_argument("--path", default=None, help="override the endpoint path")
    args = parser.parse_args(argv)
    apply_data_dir(args)
    return args


class ServeTheCallersHome(Middleware):
    """Resolve a home's files in *the caller's* home for the length of a call.

    **Registered by `house_server`, so every server has it and no tool has to
    remember it.**  The servers are one set per machine
    (`slife2.libs.host.launcher._reuse`), so the process writing an agent's turn
    file is generally not the one that was started with `--data-dir`: it is
    whichever is already up.  What decides where
    that file goes is therefore the call, which says whose home it is for
    (`slife2.libs.plugin.audience.conversation_meta`), and this is the one place that
    turns the saying into an answer — `slife2.libs.host.paths.home` for everything the
    tool reaches, including the plugins it calls in turn, because their outgoing
    calls carry the ambient home as well.

    **Around the whole message, not just the tool body.**  A call that fails, a
    listing, a cancellation: all of them are work done for one caller, and a
    home that leaked out of a call that raised would be a home the next call in
    this process silently inherited.  The context manager is what resets it.

    A message that names no home is not a message about nothing: it is the
    daemon serving its own directory, which is what a probe, a `status` and a
    hand-started server all are, and it is what `in_home("")` means.
    """

    async def on_message(
        self, context: MiddlewareContext[Any], call_next: CallNext[Any, Any]
    ) -> Any:
        named = request_home(context.fastmcp_context)
        # **A home this machine cannot resolve is refused, not relativised.**
        # The caller's path was absolute where it was written; here it is a name
        # with a drive letter or a leading slash, and `in_home` would hand it to
        # every `agent_dir` as a relative path — writing the caller's work into
        # a directory called `D:\...` under this daemon's working directory.
        # That is how a Windows instance reusing a WSL server's ports ended up
        # with its catalogue under `runtime/D:\Dev\Workspace\slife2`.
        if foreign := foreign_home(named):
            # A caller-supplied `_meta` value this machine cannot resolve is a
            # bad parameter (JSON-RPC -32602), not an internal failure: an
            # internal error would hide which field was wrong.
            raise MCPError(
                code=INVALID_PARAMS,
                message=FOREIGN_HOME.format(home=foreign),
            )
        with in_home(named):
            return await call_next(context)


def _live_owner(url: str) -> ServerRecord | None:
    """The live process this endpoint's record names, or `None` if there is none.

    **The record is keyed by the URL alone** (`runtime.record_path`), so this is
    the only question that tells a server that is *running* from the left-over
    record of one that is gone — and there is exactly one caller, which must not
    touch another process's record.

    A pid that is not alive owns nothing: that is the daemon that crashed, and
    the machine that was rebooted.  A pid that is alive is accepted as the owner
    when the start token proves it, because Windows reuses pids and a record
    whose number now belongs to an unrelated process is not a server on this
    port — the rule `launcher._stop_one` decides "is this ours to stop" by.  A
    record with no token at all is a platform that cannot prove ownership
    (`ServerRecord.start_token`), and there a live pid is the whole of the
    evidence there is.
    """
    record = read_record(url)
    if record is None or not pid_alive(record.pid):
        return None
    if not record.start_token:
        # The platform has no token, so a live pid is the whole of the evidence
        # there is.
        return record
    current = process_start_token(record.pid)
    # **An unreadable token is not a mismatch.**  `same_process` answers False
    # for both, deliberately, because it is the question "may I signal this
    # process?" and erring towards leaving it alone is safe there.  Here the
    # question is "may I overwrite its record?", and the safe answer is the
    # opposite: reading "could not prove" as "not ours" lets a second start
    # overwrite and then delete a live daemon's record, orphaning it.  A token
    # that exists and differs is the only proof of a recycled pid.
    if current is None or current == record.start_token:
        return record
    return None


#: The largest request body one of our own servers accepts.
#:
#: **The MCP SDK's 4 MiB default is not this system's ceiling to apply.**  It
#: exists to keep a peer nobody here started from making this process buffer an
#: unbounded message — the argument `plugin_transport` makes for the 1 MiB SSE
#: default on the client side — and our own clients send a whole conversation per call,
#: with attached images carried inline (`slife2.libs.turn.attachments.MAX_BYTES`
#: allows 20 MB for one file before base64 inflates it by a third).  4 MiB
#: therefore refused an attachment the system itself says is valid: `attach_image`
#: succeeded with a generated picture, and the next `stream_chat` failed with
#: "Server returned an error response" — a 413 from the SDK's middleware, before
#: the request reached the tool.
#:
#: `sys.maxsize` rather than a large number, because a number is the same wall
#: further away and there is no size at which one of our own conversations is
#: too big.  The endpoint has no authentication and a local process can already
#: call every tool on it, so the body cap is not a boundary this gives up.
MAX_REQUEST_BODY_SIZE = sys.maxsize


class _OwnedSessionManager(_fastmcp_http.FastMCPStreamableHTTPSessionManager):
    """FastMCP's streamable HTTP manager with this system's request body ceiling.

    **A subclass installed over the module's name, because FastMCP 4.1.6 takes
    no `max_request_body_size` argument** — `create_streamable_http_app` builds
    the manager inside its lifespan, where a caller cannot reach it.  The
    replacement is made in :func:`serve`, so it covers every server this system
    runs and touches no client process.

    The SDK builds its enforcing wrapper inside `__init__` with the default, so
    the wrapper is rebuilt here with this system's ceiling.  Calling the
    grandparent with the argument instead would reimplement FastMCP's own
    event-store scoping, which is the one thing its subclass adds.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.max_request_body_size = MAX_REQUEST_BODY_SIZE
        self.asgi_app = RequestBodyLimitMiddleware(
            self._handle_request, MAX_REQUEST_BODY_SIZE
        )


def serve(
    mcp: FastMCP,
    server: ServerSettings,
    args: argparse.Namespace,
    *,
    name: str,
    config_path: Any = None,
) -> None:
    """Run a server over streamable HTTP, recording that it is here.

    A server registers itself rather than being registered by whoever started
    it, because *it* is the only party that knows which config it read — and
    that is exactly what decides whether another instance may reuse it.  A
    server started by hand is indistinguishable from one started by a launcher
    once it does this, which is the point: `slife2` pointed at the same config
    reuses it either way, and an instance pointed at a *different* config sees a
    record that is not its own and refuses rather than talking to a server
    holding somebody else's key.

    **The record is claimed under a lock, and a live owner is left alone.**  The
    write is before the bind — it has to be, because `mcp.run` binds and then
    never returns until the server stops — so two instances starting together
    used to both read "no owner", both write, and the loser delete what it took
    for its own record: a live daemon with no record `down` could see.  The
    check and the write are one `record_lock` step now, and a process that finds
    a live owner does not bind at all; it leaves that record and exits.  The
    record this process wrote is the only one its `finally` clears.

    Two options are pinned explicitly even where they match the default, because
    flipping either is *silent* and a future refactor could do it without
    noticing:

    * ``json_response=False`` — with it True the response body is buffered and
      returned as one JSON document.  Progress notifications cannot be
      interleaved into a buffered body, so every stream in this system would
      stop streaming while still returning correct results.
    * ``stateless_http=True`` — no request here depends on a session surviving
      between two of them.  The agent server does keep its loops, but it names
      them with an ordinary tool argument rather than a transport session, so it
      is stateless in the sense this flag means.  See `slife2.plugins.agent.server`.

    **A non-loopback host is refused before anything is written.**  The config
    field is refused at load (`config.is_loopback_host`), but `--host` overrides
    it after the load — so the bind itself is the last place the boundary can
    be held, and a refusal leaves no record behind.
    """
    host = args.host or server.host
    port = args.port or server.port
    path = args.path or server.path
    if not is_loopback_host(host):
        raise ConfigError(
            f"{name}: {host!r} is not loopback — {LOOPBACK_BOUNDARY}; "
            f"`--host` takes `localhost` or a loopback address only"
        )
    url = ServerSettings(host=host, port=port, path=path).url
    record = ServerRecord.now(
        name=name,
        url=url,
        pid=os.getpid(),
        config=str(config_path) if config_path else "",
        version=__version__,
    )
    # **The check and the write are one cross-process step.**  Two instances
    # starting together both read "no owner" and both wrote; the loser then
    # failed to bind and its `finally` deleted the winner's record — a live
    # daemon no `down` could see.  The lock is `record_lock`, not `start_lock`:
    # the launcher holds that one while it waits for this very process to become
    # ready.
    with record_lock(url):
        owner = _live_owner(url)
        if owner is None:
            write_record(record)
    if owner is not None:
        # **A live owner is served by that process, so this one does not
        # bind.**  Said out loud: uvicorn's own "address in use" names no
        # process, and the record is the only place that answer is written down.
        # Exiting here also removes the other half of the race — the process
        # that lost the bind to a peer holding this record must not clear it.
        logger.warning(
            "%s: %s is already serving (recorded for %s, pid %d), so this "
            "instance leaves that record alone",
            name,
            url,
            owner.name,
            owner.pid,
        )
        return
    try:
        # **Before `run`, because the app is built there and its lifespan builds
        # the session manager.**  A request body carries the whole conversation
        # and its images inline; see `MAX_REQUEST_BODY_SIZE`.
        _fastmcp_http.FastMCPStreamableHTTPSessionManager = _OwnedSessionManager
        mcp.run(
            transport="http",
            host=host,
            port=port,
            # **The override, not the file's.**  `--path` is what the launcher
            # probes, and the record above is written with it; binding
            # `server.path` announced one URL and served another.
            path=path,
            # **No banner, for two reasons.**  It is ~20 lines of ASCII art at
            # every server start, in a file whose first useful line is ours; and
            # `log_server_banner` calls `check_for_newer_version`, so every start
            # of every server made an outbound request to PyPI — a network
            # dependency in a stack that otherwise starts offline.  The
            # server's name and address are on our own line above.
            show_banner=False,
            json_response=False,
            stateless_http=True,
            # **Uvicorn's default logging config would put its loggers outside
            # the mask.**  It gives `uvicorn` and `uvicorn.access` handlers of
            # their own, with `propagate = False`, and the access handler writes
            # to stdout — so a credential in a request line, and any ASGI
            # traceback, would bypass `_MaskingFormatter` entirely.  With no
            # config uvicorn adds no handlers and its records travel to the root
            # handler `configure_logging` installed, where they are masked and
            # written to stderr.
            uvicorn_config={"log_config": None},
        )
    finally:
        # A live owner returned above, before the server was started, so this
        # process is the one that wrote the record.  **A damaged record is not
        # this process's to clear**: it cannot be compared, and deleting it
        # would destroy the only evidence of what it recorded.  It is left for
        # the operator, and the shutdown still finishes.
        try:
            ours = read_record(url) == record
        except DamagedRecord as exc:
            logger.error("not clearing a damaged server record: %s", exc)
            ours = False
        if ours:
            clear_record(url)


class ASGICancellationFilter(logging.Filter):
    """Drop uvicorn's traceback for a request cancelled on the way down.

    **A shutdown is not a crash.**  uvicorn treats anything escaping an ASGI
    application as an error and writes `Exception in ASGI application` with a
    traceback — `CancelledError` included.  A long-lived stream (the TUI's
    `attach`, an agent's `watch`) has no completion to wait for, so uvicorn ends
    it by cancelling the task at FastMCP's two-second graceful limit, which
    would close every `slife2 down` with a stack trace naming a normal stop as a
    fault.  The cancellation is the mechanism, and this is the one record it
    makes that is not worth a line.

    **Only that record.**  Another logger, another message, or a genuine
    exception escaping a handler still reaches the log with its traceback —
    this filter is a name, a message and an exception type, not a level.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name != "uvicorn.error":
            return True
        if not record.getMessage().startswith("Exception in ASGI application"):
            return True
        info = record.exc_info
        if not info:
            return True
        kind, value = info[0], info[1]
        cancelled = isinstance(value, asyncio.CancelledError) or (
            isinstance(kind, type) and issubclass(kind, asyncio.CancelledError)
        )
        return not cancelled


class _MaskingFormatter(logging.Formatter):
    """A formatter that shows resolved credentials in their masked form."""

    def format(self, record: logging.LogRecord) -> str:
        return masked(super().format(record))


def _log_level() -> tuple[int, str]:
    """The root level, and the name asked for when it was not one.

    **The level is an operator's, not a build's.**  Every debugging line in this
    project is written at DEBUG, so without a lever seeing one would mean
    editing the code and restarting the stack.  `SLIFE2_LOG_LEVEL` is that
    lever — read per process, so one noisy server can be raised without turning
    DEBUG on for every server.

    The reading itself is `slife2.helpers.loglevel`'s, the one decoder
    `slife2 status` warns from as well: two rules for one environment variable
    could have the warning name a level the daemon rejects.
    """
    return loglevel.configured_level()


def _root_handler() -> logging.Handler:
    """The one handler every server writes through: mask, trace, and filter.

    A named function rather than three lines inside `configure_logging` because
    the filters are the part worth pinning, and a test that checked them by
    calling `configure_logging` would install a logging configuration over the
    process it runs in.  Here it builds the handler and touches no global.
    """
    handler = logging.StreamHandler()
    handler.setFormatter(
        _MaskingFormatter(
            "%(asctime)s %(levelname)s %(name)s:%(slife_trace)s %(message)s"
        )
    )
    handler.addFilter(logcontext.TraceFilter())
    handler.addFilter(ASGICancellationFilter())
    return handler


def configure_logging() -> None:
    """Log to stderr, never stdout — and never with a credential in the clear.

    stdout is not free here: on a stdio transport it *is* the protocol channel,
    and even over HTTP the house rule is that model output must never be
    printed to a console whose codepage may not be UTF-8 — a `UnicodeEncodeError`
    mid-turn is a worse failure than a log line nobody reads.

    **The formatter is the masking point.**  A log line is assembled from the
    message, its arguments and a traceback, and any of the three can carry a
    value a caller resolved; masking in the finished string covers all three.
    The noisy HTTP and provider loggers are pinned above DEBUG for the same
    reason: their debug output can include request headers.

    **The trace is the formatter's other field.**  `logcontext.TraceFilter` puts
    the call's conversation on every record (see that module), and the format
    prints it only when there is one, so a start-up line and a `mcp:` server's
    own output keep the shape they always had.  The filter is on the *handler*,
    not the root logger: a record that reached a different handler (a library's
    own, during a test) is not ours to prefix.

    **Uvicorn's access log is pinned down too.**  `serve` passes
    `log_config=None` so those records reach this formatter and are masked — but
    they are one line per MCP request, a fifth of the chatter and with no tool
    name on it.  A request line is a DEBUG fact; `uvicorn.error` stays at INFO
    because "Started server process"/"Application startup complete" are the run
    boundaries a reader uses.

    **And the one error uvicorn writes for a normal stop is dropped.**  A stream
    that is held open by design cannot complete on request, so uvicorn cancels
    it at the graceful limit and logs `CancelledError` as an application
    exception; `ASGICancellationFilter` removes that record and nothing else,
    which is what makes `slife2 down` end without a stack trace.
    """
    level, bad = _log_level()
    logging.basicConfig(level=level, handlers=[_root_handler()], force=True)
    for noisy in (
        "httpx",
        "httpx2",
        "httpcore",
        "httpcore2",
        "openai",
        "anthropic",
        "mcp",
        "fastmcp",
        "uvicorn.access",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if bad:
        logging.getLogger(__name__).warning(
            "SLIFE2_LOG_LEVEL=%r is not a level this knows; logging at INFO", bad
        )


def serve_plugin(
    argv: list[str] | None,
    *,
    server_name: str,
    config_key: str,
    build: Callable[[Config], FastMCP],
    logger: logging.Logger,
    note: Callable[[Config], str] | None = None,
    require: Callable[[Config], str] | None = None,
) -> int:
    """The `main` **every** server in this system shares.

    One process per plugin, so the only thing that differs between any two of
    them is which config key their address is filed under, which server they
    build, and what they say about it — those are the three hooks.  The only
    servers that do not call this directly are the three model backends,
    through `slife2.plugins.llm.server_common.serve_backend`, which is a wrapper
    over this and not a second implementation.

    `note` is the one thing a server wants to add to its start-up line — "turns
    in <dir>", "N plugin(s) to ask" — and it is a *callable* because the config
    it reports on is only loaded in here.  It returns the text **inside** the
    parentheses; the parentheses are this function's, so no caller can produce
    a half-formatted line.  `logger` is the caller's, so a line still lands
    under the name of the server that wrote it rather than this module's.

    **Three things stop a start here, and all are configuration answers.**  The
    config itself may be missing or unusable (`ConfigError` from `find_config_path`
    or `load`), `require` may say what this server cannot serve without —
    a model protocol no provider in the config speaks is the whole of that —
    and a `--host` beyond loopback is refused, because every server here is
    unauthenticated (`config.is_loopback_host`).
    All three are written as `"<server>: <sentence>"` to **stderr**, returning 2 —
    the same answer `slife2` gives a server that would not come up: two lines
    and no stack, because nothing has been drawn yet and the fix is an edit to
    the file the sentence names.  Said rather than raised, and the reason is
    that these are *configuration* answers rather than faults: a missing file,
    or a config that names no provider for a protocol, is a machine that cannot
    be what was asked, and the correct behaviour is to not start, loudly.

    Note where the answer does **not** go: stdout.  `configure_logging` states
    why nothing in this system prints model output, and the same argument covers
    a start-up refusal — a console whose codepage is not UTF-8 is a
    `UnicodeEncodeError` waiting for the first non-ASCII character in a server
    name.  A refusal that cannot be printed is not a refusal.
    """
    args = parse_serve_args(argv, server_name)
    configure_logging()
    # **Before `serve`, because the loop is uvicorn's and is made inside it.**
    # A server holds a connection per client, and a client that leaves in the
    # middle of a streamed answer is the ordinary way one ends; `proactor`
    # states what Windows then does to the close.
    tolerate_reset_on_close()
    try:
        config_path = find_config_path()
        config = load()
    except ConfigError as exc:
        print(f"{server_name}: {exc}", file=sys.stderr)
        return 2

    address = config.server(config_key)
    if require is not None and (missing := require(config)):
        print(f"{server_name}: {missing}", file=sys.stderr)
        return 2
    host = args.host or address.host
    if not is_loopback_host(host):
        # Refused before the start-up line: a log must not say "serving" about
        # a server that refused to start.  The config field is refused at load,
        # so what reaches here is `--host` — the same answer as every other
        # configuration refusal, one sentence and exit 2.
        print(
            f"{server_name}: {host!r} is not loopback — {LOOPBACK_BOUNDARY}; "
            f"`--host` takes `localhost` or a loopback address only",
            file=sys.stderr,
        )
        return 2

    # **A start-up line has to say which run it is.**  Logs are appended across
    # restarts, and a person reading one has no other way to tell one instance
    # from the next — or one data directory from another when two stacks share
    # a machine.  The pid and the config are the two facts the `servers/`
    # record already keeps, put where the reader already is.
    logger.info(
        "serving %s on http://%s:%d%s%s (pid %d, data-dir %s%s)",
        server_name,
        host,
        args.port or address.port,
        args.path or address.path,
        f" ({note(config)})" if note is not None else "",
        os.getpid(),
        data_dir(),
        f", config {config_path}",
    )
    serve(
        build(config),
        address,
        args,
        name=server_name,
        config_path=config_path,
    )
    # The other half of the start line: without it a log that simply stops and
    # one that was stopped look the same, and the next start's line is the only
    # thing that would have told them apart.
    logger.info("%s: stopped", server_name)
    return 0
