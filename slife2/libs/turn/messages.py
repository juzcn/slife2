"""The neutral message model — the one vocabulary every plugin shares.

Why OpenAI-shaped
-----------------
This is deliberately the *OpenAI* chat-completions shape, not a bespoke format
that each provider translates into.  The OpenAI wire format is the intersection
everything speaks: DeepSeek, Ollama, vLLM, OpenAI itself, and most gateways.  A
bespoke middle format would mean two translations per provider (theirs and ours)
instead of one, buying nothing but symmetry.

It also means this module *is* the JSON that crosses `stream_chat`: the agent
loop hands a list of :meth:`Message.to_wire` dicts to the LLM MCP server, and an
Anthropic-backed server — living in a different process, possibly on a different
machine — is the only place that has to care that Anthropic disagrees.

Dataclasses rather than dicts
-----------------------------
Raw dicts would make every consumer remember whether a tool call is
``{"id", "function": {"name", "arguments"}}`` or something flatter, and whether
``arguments`` is a dict or a JSON string.  Dataclasses answer those questions
once, in :meth:`ToolCall.to_wire`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, cast

logger = logging.getLogger(__name__)

#: The four roles the loop and both providers agree on.  `tool` carries a tool's
#: result back to the model, addressed by `tool_call_id`.
Role = Literal["system", "user", "assistant", "tool"]


class UnreadableMessage(ValueError):
    """A message carries no readable role, or no readable tool call.

    **Damage, not a gap to infer.**  The sender wrote a role this build does not
    know, a `tool_calls` entry that is not an object, or neither field at all;
    guessing would give the model history a shape nobody stated.  The turn fails
    with the message, and the sender's build is what needs repairing.  A stored
    body with the same damage is caught at the row
    (`slife2.libs.store.db._readable_message`).
    """


def read_arguments(name: str, raw: str) -> tuple[dict[str, Any], str | None]:
    """The arguments *raw* carries, or why the call must not be dispatched.

    **An empty string is a call with no arguments; anything else must be a JSON
    object.**  `[]`, `null` and `5` parse and are still not arguments — the
    protocol says a call's arguments are an object — so they are refused rather
    than read as `{}`.  An empty dict is not a neutral stand-in: it runs a tool
    on defaults the model never chose, and the tool's own complaint then blames
    the wrong mistake (a missing required argument, from a call the model got
    wrong in a different way).

    The sentence names the tool and carries the first 200 characters of what
    arrived, because the reader is the model and that is what it needs to redo
    the call.  The call is not dispatched; the error is its answer.
    """
    if not raw.strip():
        return {}, None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {}, (
            f"tool call {name!r} was not run: its arguments are not JSON "
            f"({exc}): {raw[:200]!r}"
        )
    if not isinstance(parsed, dict):
        return {}, (
            f"tool call {name!r} was not run: its arguments are not a JSON "
            f"object but {type(parsed).__name__}: {raw[:200]!r}"
        )
    return parsed, None


@dataclass
class ToolCall:
    """A complete tool call the model asked for.

    `arguments` is always a parsed dict.  Providers stream it as a JSON *string*
    in fragments and the fragments are reassembled by the LLM server, so nothing
    downstream of that hop ever sees a half-parsed call or a raw string.

    **A call whose arguments are not a JSON object carries `error` and is never
    dispatched.**  `arguments` is then empty and `raw_arguments` holds what the
    wire said, because a reader needs both facts: the tool must not run on
    arguments the model never sent, and the record must show what it did send.
    `ToolRegistry.execute` answers the error text with `ok=False` and does not
    invoke the tool.
    """

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    #: Why this call cannot be dispatched, or `None`.  Set only when the wire's
    #: arguments are neither empty nor a JSON object — see `read_arguments`.
    error: str | None = None
    #: The arguments exactly as the wire carried them, kept only beside `error`;
    #: `to_wire` sends these back rather than an empty object, so a stored turn
    #: records what the model actually wrote.
    raw_arguments: str | None = None

    def to_wire(self) -> dict[str, Any]:
        """Render as the OpenAI tool-call object.

        `arguments` is re-serialised to a JSON string here because that is what
        the wire format requires — the awkwardness is theirs, and this method is
        the single place it is dealt with.

        **The encoding we do is ASCII**, so a payload this serializer builds
        survives a server log on a console whose codepage is not UTF-8 — a
        mojibake log line is a worse failure than an escaped one.  A damaged
        call's `raw_arguments` is the exception: it is the wire's own text,
        kept so the stored turn records what the model actually wrote, and it
        is forwarded as it arrived.
        """
        rendered = (
            self.raw_arguments
            if self.raw_arguments is not None
            else json.dumps(self.arguments, ensure_ascii=True)
        )
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": rendered},
        }

    @classmethod
    def from_wire(cls, raw: dict[str, Any]) -> ToolCall:
        """Rebuild from the OpenAI tool-call object.

        **A call whose arguments are not a JSON object is kept, marked, and
        not dispatched.**  Invalid JSON and valid JSON that is not an object are
        the same damage: the call is still a call — its id is what a result
        answers, and its name is what the model needs to hear — so it is decoded
        with `error` set and the tool never runs.  `to_wire` sends the original
        text back, so the record keeps what the model wrote rather than an empty
        object it never sent.

        The same reading is in `read_arguments`, and it is the same sentence the
        LLM server uses when it assembles a damaged provider stream: one rule,
        whichever hop the call came through.

        **The nesting is checked too.**  A `function` that is not a mapping —
        absent, `null`, or a scalar — is not a call this build can read:
        reaching into it raised `AttributeError`, which is not the `KeyError`
        the model client turns into its named "a model server from another
        build" refusal.  It is a shape refusal, so it raises `KeyError` rather
        than inventing a call.  **A name is part of the shape**: a call with no
        readable `name` has nothing to dispatch and nothing a provider accepts
        back, so it is refused here rather than recorded as a call to `""`.
        """
        if not isinstance(raw, Mapping):
            raise KeyError(f"a tool call is not an object but {type(raw).__name__}")
        function = raw.get("function")
        if not isinstance(function, Mapping):
            raise KeyError(
                "a tool call's `function` is not an object but "
                f"{type(function).__name__}"
            )
        call_id = str(raw.get("id") or "")
        name = function.get("name")
        if not isinstance(name, str) or not name:
            raise KeyError("a tool call's `function` has no readable `name`")
        raw_args = function.get("arguments")

        if isinstance(raw_args, dict):
            return cls(id=call_id, name=name, arguments=raw_args)
        if raw_args is None:
            # Absent is a call with no arguments — a real value, not damage.
            return cls(id=call_id, name=name)
        if isinstance(raw_args, str):
            arguments, error = read_arguments(name, raw_args)
            return cls(
                id=call_id,
                name=name,
                arguments=arguments,
                error=error,
                raw_arguments=raw_args if error is not None else None,
            )

        # Neither a string nor an object is not a shape this build writes; it
        # is still damage, and it is named rather than dropped.
        rendered = json.dumps(raw_args, ensure_ascii=True, default=str)
        return cls(
            id=call_id,
            name=name,
            error=(
                f"tool call {name!r} was not run: its arguments are not a JSON "
                f"object but {type(raw_args).__name__}: {rendered[:200]!r}"
            ),
            raw_arguments=rendered,
        )


@dataclass
class Message:
    """One entry in a conversation.

    `content` is optional because an assistant turn that only calls tools has no
    text, and a tool result's payload is also carried on `content`.

    It is a string *or* a list of content parts — the OpenAI shape, where a
    message carrying an image is a list of `{"type": "text"}` and
    `{"type": "image_url"}` blocks, and the neutral document and audio parts are
    `{"type": "file"}` and `{"type": "input_audio"}` blocks carrying their
    sources and format.
    Keeping that as the neutral form means a plain message stays plain (the
    common case, and the one that has to stay readable), and only a message with
    an attachment pays for the structure.
    """

    role: Role
    content: str | list[dict[str, Any]] | None = None
    #: Assistant turns only — the model's own reasoning, when it reported any.
    #:
    #: **Not one of the OpenAI wire's fields**, and it travels anyway: this is
    #: the shape *we* pass a conversation around in, and each provider adapter
    #: builds its own request from it — so a field the provider has no name for
    #: can ride here and be renamed or dropped at the edge.  That is what makes
    #: the two things reasoning has to do possible at once: `openai_server`
    #: re-sends it as DeepSeek's `reasoning_content`, `anthropic_server` as a
    #: `thinking` block (signed, or unsigned when the gateway signed nothing),
    #: and the responses server drops it, because that shape has no place for it.
    #:
    #: Kept on the message rather than only streamed at the reader, because the
    #: turn log stores messages: a conversation read back after a restart that
    #: has lost the reasoning has a hole in it, and the hole is exactly where
    #: the reader was looking.
    thinking: str = ""
    #: The provider's own reasoning payload for this assistant turn, exactly as
    #: it arrived — opaque to this build and returned unmodified by the adapter
    #: that wrote it.
    #:
    #: Two wires require this, and neither accepts the readable `thinking` in its
    #: place: Anthropic's Messages API rejects a tool loop whose assistant
    #: thinking blocks were not returned beside the tool results (the signed
    #: blocks must go back unmodified), and OpenAI's Responses API rejects one
    #: whose reasoning items were dropped when `store: false`.  The drop was
    #: deliberate and tested, and it is why a first-party reasoning model failed
    #: on the second call of every tool loop.
    #:
    #: Shaped `{"model": <the API model that produced it>, "blocks": [<opaque>]}`
    #: rather than a bare list: a conversation can be moved to another model
    #: (`model_switch`), and a signed block replayed to a model that did not
    #: produce it is a 400.  Each adapter sends the blocks only when the model
    #: matches the one it is calling.  Empty means none.
    reasoning: dict[str, Any] | None = None
    #: Assistant turns only — the calls this turn is asking for.
    tool_calls: list[ToolCall] = field(default_factory=list)
    #: Tool turns only — which call this is the result of.
    tool_call_id: str | None = None
    #: Where the message came in on, for the turns the harness wrote rather than
    #: the model.
    #:
    #: **Display metadata and the record, and the one field here a provider
    #: never sees.**  A message that cut into a running turn is written as a
    #: tool pair, and the channel is how a screen tells a real delivery from a
    #: `_check_new_input` pair that took nothing; the pair's answer is drawn as
    #: the harness note, so this rides the message for the record and that check
    #: rather than for a bubble.  `to_wire` deliberately omits
    #: it — the model's request has no such field — and `to_record` is what
    #: keeps it in the turn log.  Empty for every message that did not cut in,
    #: which is every message a model or a person wrote.
    channel: str = ""
    #: The message's id in the live view, in the selected `messages.live_context`
    #: policy's scheme (`MessagesPolicy.turn_message_id` / `live_id`; the
    #: shipped kind spells a saved turn's `{turn_id}.{index}` and the running
    #: turn's `cur.{index}`).  **Derived and never stored**, like the `[TURN:]`
    #: footnote: a rebuilt row's ids are set from the row, a live turn's are
    #: assigned when its id arrives, and the view derives the running turn's
    #: from its offset and recomputes the rest.  `to_wire` and `to_record` both
    #: omit it; the model sees the `[MESSAGE:{"id": …}]` annotation the view
    #: appends — into a tool result's content, or into an assistant message's
    #: thinking — which is the same id in the one place the model reads.  A
    #: user message and an assistant answer's content carry none.  Empty for
    #: the system prompt, which is not addressable.
    mid: str = ""

    def to_wire(self) -> dict[str, Any]:
        """Render as the message our own hop carries.

        The OpenAI chat message, plus `thinking` where there is any — the one
        key on this dict a provider may not know (see the field).  Whoever
        builds a provider's request is what turns this into that provider's
        shape, and `slife2.plugins.llm.openai_server` is where the one rename lives.

        Keys that do not apply to the role are omitted rather than sent as null:
        several OpenAI-compatible servers (vLLM, some gateways) reject a `tool`
        message carrying a `tool_calls` key, and an assistant message with
        `tool_call_id: null` is a 400 on others.  `thinking` is omitted on the
        same terms: an absent key and an empty one mean the same thing, and the
        absent spelling is what a turn stored before this field existed has.
        """
        payload: dict[str, Any] = {"role": self.role}
        # `content` is sent as an empty string rather than null when there are
        # tool calls: OpenAI accepts null there, but Ollama and a few gateways
        # do not, and an empty string is accepted by all of them.
        if self.content is not None:
            payload["content"] = self.content
        elif self.tool_calls:
            payload["content"] = ""

        if self.thinking:
            payload["thinking"] = self.thinking
        if self.reasoning:
            payload["reasoning"] = self.reasoning
        if self.tool_calls:
            payload["tool_calls"] = [c.to_wire() for c in self.tool_calls]
        if self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        return payload

    def to_record(self) -> dict[str, Any]:
        """The stored shape: the wire's, plus the metadata only a reader needs.

        **One method rather than a second writer in the turn log.**  The store
        is handed messages as dicts (`slife2.plugins.agent.recording.Recorder.record`), and
        a display field added at that call site would be a second answer to what
        a message is — on the path that has to agree with the live list exactly.
        So the wire stays the model's shape and this adds what the record keeps
        beyond it; a field that is not display metadata belongs on neither.
        """
        payload = self.to_wire()
        if self.channel:
            payload["channel"] = self.channel
        return payload

    @classmethod
    def from_wire(cls, raw: dict[str, Any]) -> Message:
        """Rebuild from the message our own hop carries.

        Normalises the one asymmetry `to_wire` introduces: it sends `""` as the
        content of a tool-calling assistant turn, where this stores `None`.  Both
        mean "no text", and letting two spellings of that circulate is how a
        later comparison surprises someone.
        """
        tool_calls = [ToolCall.from_wire(c) for c in raw.get("tool_calls") or []]
        content = raw.get("content")
        if content == "" and tool_calls:
            content = None

        role = raw.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            # **A message with no readable role is damage, and inferring one is
            # the worst answer**: "user" puts words in the person's mouth, and
            # "assistant" makes the model the author of something it did not
            # say.  The shape can suggest an arm, but a suggestion is not the
            # sender's fact; the payload is refused, the message names it, and
            # the turn fails.  A stored body with the same damage is caught one
            # level earlier (`_readable_message`), where it is a damaged row.
            raise UnreadableMessage(
                f"a message carried no readable role ({raw.get('role')!r}); "
                "the sender's build is damaged — repair the process that "
                "produced it"
            )

        return cls(
            role=cast(Role, role),
            content=content,
            thinking=str(raw.get("thinking") or ""),
            reasoning=_reasoning_payload(raw.get("reasoning")),
            tool_calls=tool_calls,
            tool_call_id=raw.get("tool_call_id"),
            channel=str(raw.get("channel") or ""),
            mid=str(raw.get("_mid") or ""),
        )


def _reasoning_payload(raw: Any) -> dict[str, Any] | None:
    """A message's opaque reasoning payload, read as absent when it is not one.

    **Opaque is not unreadable.**  This build never looks inside the envelope,
    but it does know its shape — a mapping with a `blocks` list — because the
    adapters depend on that to find it.  A value of another shape is damage
    from another build; it is named and dropped rather than passed to a
    provider that would answer with a 400 about a field nobody wrote.
    """
    if raw is None:
        return None
    if isinstance(raw, dict) and isinstance(raw.get("blocks"), list):
        return raw
    logger.warning(
        "a message carried a reasoning payload this build cannot read (%r); "
        "dropping it",
        type(raw).__name__,
    )
    return None


@dataclass(frozen=True)
class ToolSpec:
    """A tool advertised to the model: what it is called and how to call it.

    `parameters` is JSON Schema.  It is authored once, in :mod:`slife2.libs.turn.tools`,
    and both providers derive their own encoding from it.
    """

    name: str
    description: str
    parameters: dict[str, Any]

    def to_wire(self) -> dict[str, Any]:
        """Render as the OpenAI tool object (the shape `stream_chat` accepts)."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    @classmethod
    def from_wire(cls, raw: dict[str, Any]) -> ToolSpec:
        """Rebuild from the OpenAI tool object."""
        function = raw.get("function") or {}
        return cls(
            name=str(function.get("name") or ""),
            description=str(function.get("description") or ""),
            parameters=function.get("parameters") or {},
        )


@dataclass(frozen=True)
class Usage:
    """Token counts for one model call.

    Frozen and addable so the loop can accumulate a turn's usage with `+=`
    without a mutable accumulator threaded through the streaming code.

    **`cache_read` and `cache_creation` are parts of `prompt_tokens`, not
    additions to it.**  Every provider that reports them counts the cached
    prefix inside its own prompt count — Anthropic's `input_tokens` is the
    *uncached* remainder, so its adapter adds the two cache fields back in;
    OpenAI-compatible wires already include them — and this class keeps that
    same rule so a total is the whole prompt either way.  `total_tokens`
    therefore stays prompt + completion, and the two cache fields are the
    breakdown a cache-hit ratio is computed from.  A provider that reports
    neither leaves both zero.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    #: Prompt tokens served from the provider's prefix cache.
    cache_read: int = 0
    #: Prompt tokens the provider wrote to its prefix cache on this call.
    cache_creation: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            cache_read=self.cache_read + other.cache_read,
            cache_creation=self.cache_creation + other.cache_creation,
        )

    def to_wire(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cache_read": self.cache_read,
            "cache_creation": self.cache_creation,
        }

    @classmethod
    def from_wire(cls, raw: dict[str, Any] | None) -> Usage:
        raw = raw or {}
        return cls(
            prompt_tokens=int(raw.get("prompt_tokens") or 0),
            completion_tokens=int(raw.get("completion_tokens") or 0),
            cache_read=int(raw.get("cache_read") or 0),
            cache_creation=int(raw.get("cache_creation") or 0),
        )


@dataclass(frozen=True)
class StreamChatResult:
    """The complete assistant message — the authoritative result of `stream_chat`.

    This, not the accumulated progress deltas, is what the agent loop appends to
    the conversation.  Progress notifications are a *display* channel: they can
    be dropped, delayed, or coalesced by the transport without the conversation
    ever noticing, which is exactly the property that makes streaming over MCP
    safe to build on.
    """

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    #: The model's reasoning, for the models that reported any.
    #:
    #: Here as well as on the progress stream, and for the same reason `text` is:
    #: the chunks are how reasoning is *watched* and this is what the turn
    #: *keeps*.  A caller that accumulated it from the deltas would be trusting
    #: the display channel for a fact about the record — which is the mistake
    #: this class exists to prevent, one field over.
    thinking: str = ""
    #: The provider's own reasoning payload, as `Message.reasoning` carries it.
    #: `{}` when there is none, so the wire keeps one type per key rather than a
    #: null this build never writes.
    reasoning: dict[str, Any] = field(default_factory=dict)
    usage: Usage = field(default_factory=Usage)
    stop_reason: str = ""

    def to_wire(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "tool_calls": [c.to_wire() for c in self.tool_calls],
            "thinking": self.thinking,
            "reasoning": self.reasoning,
            "usage": self.usage.to_wire(),
            "stop_reason": self.stop_reason,
        }

    @classmethod
    def from_wire(cls, raw: dict[str, Any] | None) -> StreamChatResult:
        """Rebuild the result this build's `to_wire` wrote.

        `None` is FastMCP's "the far end sent no structured content" and reads
        as an empty result; the caller that cannot tell that from an empty
        answer must guard the shape before it gets here (`slife2.clients.model`).

        **A mapping must carry every key `to_wire` writes, in the shape it
        writes.**  A hole and a null are two spellings of a value this build
        cannot read: `to_wire` never emits either, so defaulting one would
        invent an empty answer out of another build's unreadable one — the
        confident negative SDD Appendix C forbids.  The value check is one rule
        for all six keys rather than a special case per null the field names.
        """
        if raw is None:
            return cls()
        shape: dict[str, type] = {
            "text": str,
            "tool_calls": list,
            "thinking": str,
            "reasoning": dict,
            "usage": dict,
            "stop_reason": str,
        }
        missing = sorted(shape.keys() - raw.keys())
        if missing:
            raise KeyError(f"stream_chat result is missing {', '.join(missing)}")
        wrong = sorted(
            key for key, kind in shape.items() if not isinstance(raw[key], kind)
        )
        if wrong:
            raise KeyError(
                f"stream_chat result has no readable {', '.join(wrong)}: this "
                "build writes one value of a known shape for every key, and "
                "this is not one"
            )
        if not all(isinstance(call, dict) for call in raw["tool_calls"]):
            raise KeyError("stream_chat result has a tool call that is not an object")
        if raw["reasoning"] and not isinstance(raw["reasoning"].get("blocks"), list):
            raise KeyError("stream_chat result has no readable reasoning")
        # **The usage counts are integers, not text a cast accepts.**  The
        # shape table only says the usage is a mapping; `int("12")` would read
        # a foreign build's string as a measurement and `int("abc")` raised a
        # `ValueError` past the client's `KeyError` guard.  A hole or a
        # non-integer is this build's "cannot read it" sentence.
        bad = sorted(
            key
            for key in Usage().to_wire()
            if not isinstance(raw["usage"].get(key), int)
            or isinstance(raw["usage"].get(key), bool)
        )
        if bad:
            raise KeyError(
                "stream_chat result has no readable usage "
                + ", ".join(f"`{key}`" for key in bad)
            )
        return cls(
            text=raw["text"],
            tool_calls=tuple(ToolCall.from_wire(c) for c in raw["tool_calls"]),
            thinking=raw["thinking"],
            reasoning=raw["reasoning"],
            usage=Usage.from_wire(raw["usage"]),
            stop_reason=raw["stop_reason"],
        )
