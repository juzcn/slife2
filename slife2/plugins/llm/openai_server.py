"""slife2-llm-openai — every OpenAI-compatible provider, behind MCP.

**One process per wire protocol, not per provider.**  This process serves every
provider in the config whose `api` is `openai-completions`, and
`stream_chat(provider=...)` says whose credentials and model list a given call
uses.  A process per provider would be more processes buying nothing: they all
speak one format, and this way a provider nobody calls never has its key
resolved at all.  It holds no state between calls.

"OpenAI-compatible" is doing real work in that sentence.  The same code serves
OpenAI, DeepSeek, Ollama, vLLM, scnet, and most gateways, because they all speak
the chat-completions wire format — which is exactly why that format was chosen
as the neutral one in `slife2.libs.turn.messages`.

**One field is translated rather than passed on.**  The neutral message carries
the model's own reasoning, because a turn log stores messages and a conversation
read back with the reasoning stripped has a hole exactly where the reader was
looking — but the chat-completions wire has no such field.  `reasoning_content`
is DeepSeek's name for it, and `to_provider_messages` is where it is renamed:
that function is the whole of the difference between what we carry and what a
provider is sent.  The other two protocols build their requests field by field
and so drop it, which reaches the same result from the other side.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

from slife2.libs.host.config import ModelSettings, plugin
from slife2.libs.model.base import Chunk, Finish, ProviderEvent, Streamer, ToolCallDelta
from slife2.libs.turn.attachments import AUDIO_FORMATS
from slife2.libs.turn.messages import Message, ToolSpec, Usage
from slife2.plugins.llm.server_common import (
    THINKING_BUDGET_SHARE,
    WireParts,
    _data_url,
    build_backend_server,
    content_parts,
    forced_tool,
    sdk_client_factory,
    sdk_streamer,
    serve_backend,
)

logger = logging.getLogger(__name__)


#: The wire protocol this process speaks — and the key its address lives under.
API = "openai-completions"

SERVER_NAME = plugin(API).name


def _file_fields(document: dict[str, Any]) -> dict[str, Any] | None:
    """An accepted document source as the fields of this wire's `file` part.

    Chat completions takes document bytes inline (`file_data` is a base64 data
    URL); it has no field for a remote file URL, so one is dropped and named —
    a `file_data` holding a URL would be a 400 on every call that carried it.
    """
    url = document.get("file_data")
    parsed = _data_url(url) if isinstance(url, str) and url else None
    if parsed is None or not parsed[1]:
        source = (
            document.get("file_url")
            if isinstance(document.get("file_url"), str)
            else url
        )
        logger.warning(
            "openai-completions: dropping a document from %r source — this wire "
            "takes `file_data` as an inline data URL with a payload, so the "
            "caller's document goes with it",
            (str(source or "").partition(":")[0] or str(source or "")),
        )
        return None
    file: dict[str, Any] = {"file_data": url}
    name = document.get("filename")
    if isinstance(name, str) and name:
        file["filename"] = name
    return {"file": file}


def _audio_fields(audio: dict[str, Any]) -> dict[str, Any] | None:
    """An accepted audio source as the fields of this wire's `input_audio` part.

    The wire names a format (`wav` or `mp3`) beside raw base64 bytes, so an
    unknown format or an empty payload is dropped and named rather than sent
    mislabelled.
    """
    data = audio.get("data")
    fmt = audio.get("format")
    if not isinstance(data, str) or not data or fmt not in set(AUDIO_FORMATS.values()):
        logger.warning(
            "openai-completions: dropping an audio part with format %r — this "
            "wire takes wav or mp3 audio with a payload, so the caller's audio "
            "goes with it",
            fmt,
        )
        return None
    return {"input_audio": {"data": data, "format": fmt}}


#: This wire's part names and the fields each non-text part carries beside its
#: type.  The neutral shape is the chat-completions shape, so text, images,
#: documents and audio pass through when their sources are ones this wire reads.
_WIRE = WireParts(
    server="openai-completions",
    text="text",
    image="image_url",
    image_fields=lambda url: {"image_url": {"url": url}},
    document="file",
    document_fields=_file_fields,
    audio="input_audio",
    audio_fields=_audio_fields,
)


def thinking_parameter(settings: ModelSettings) -> dict[str, Any] | None:
    """The `thinking` field to send, or None to send none.

    The OpenAI-compatible wire has no standard thinking parameter, so this is
    conservative on purpose: **an absent `compat.thinking` means send nothing**.
    Gateways differ on whether they accept the field and what shape they want,
    and a 400 on an unknown parameter is a much worse failure than not asking a
    model to think — especially as the ones that reason natively (DeepSeek's
    reasoners among them) do it unasked, and report it in `reasoning_content`,
    which this adapter reads either way.

    Set `compat.thinking: enabled` to ask explicitly, `disabled` to forbid it,
    and `omit` to say so out loud.

    **A value outside those spellings is refused, not read as "send nothing".**
    The field has a closed set, and a typo (`enabledd`) used to fall through the
    match to `case _` — so the operator's intent was dropped with no word while
    the request went out unchanged, the deformation SDD Appendix C names: a weaker path
    silently standing in for the one that was asked for.  The refusal names the
    value and the spellings this adapter knows.
    """
    match settings.thinking:
        case "enabled":
            # **The budget is a share of a number the config has to have said.**
            # An absent `max_tokens` must not become an adapter-invented output
            # budget — the thinking budget is half of it, so the invented number
            # would decide how long the model could think.  `thinking: enabled`
            # without a cap is a configuration that cannot be satisfied, and SDD
            # Appendix C's rule is to say so where it is used.
            if not settings.max_tokens:
                raise ValueError(
                    f"{settings.model}: compat.thinking is `enabled` and the "
                    "model declares no `max_tokens`, which is what the thinking "
                    "budget is a share of — set one, or write `omit`."
                )
            budget = int(settings.max_tokens * THINKING_BUDGET_SHARE)
            return {"type": "enabled", "budget_tokens": budget}
        case "disabled":
            return {"type": "disabled"}
        case "omit" | "":
            return None
        case other:
            raise ValueError(
                f"{settings.model}: compat.thinking {other!r} is not a spelling "
                f"this adapter knows — write `enabled`, `disabled` or `omit`, or "
                f"leave the field absent to send nothing."
            )


def to_provider_messages(
    messages: list[Message], *, reasoning: bool
) -> list[dict[str, Any]]:
    """The messages as this wire wants them — the one place the two differ.

    `thinking` is carried on the neutral message for the reason it exists: a
    turn log stores messages, and a conversation read back with the reasoning
    stripped has a hole in it.  This wire has no such field, and DeepSeek's name
    for the same thing is `reasoning_content` — so here it is renamed, and this
    function is the whole of the difference between what we carry and what a
    provider is sent.  The other two adapters build their requests field by
    field and so drop it, which reaches the same result from the other side.

    **The empty string is the load-bearing part.**  When its reasoners are asked
    to think, the DeepSeek API requires `reasoning_content` on *every* assistant
    message in the history and answers 400 when one is missing — and a harness
    pair, or an assistant message whose model reported nothing, is exactly such
    a message.  So "no reasoning" and "no field" have to be spelled differently,
    and only one of the two is accepted.

    `reasoning` is the model's own `reasoning: true`: the flag that says a model
    thinks is the flag that says its thinking comes back to it.  A model without
    it gets neither the field nor the empty filler, because an endpoint that
    never reports reasoning is an endpoint whose acceptance of the key is
    unknown.
    """
    converted: list[dict[str, Any]] = []
    for message in messages:
        wire = message.to_wire()
        thinking = wire.pop("thinking", "")
        # The chat-completions wire has no name for another wire's reasoning
        # blocks either; they are replayed by the adapters that wrote them.
        wire.pop("reasoning", None)
        if thinking:
            wire["reasoning_content"] = thinking
        elif reasoning and message.role == "assistant":
            wire["reasoning_content"] = ""
        content = wire.get("content")
        if isinstance(content, list) and message.role != "tool":
            # Documents and audio are neutral parts the chat wire spells
            # differently; text and images come out identical to what was there.
            wire["content"] = content_parts(content, _WIRE)
        converted.append(wire)
    return converted


def build_request(
    messages: list[Message],
    tools: list[ToolSpec],
    settings: ModelSettings,
    *,
    tool_choice: str = "",
    thinking: str = "",
    temperature: float | None = None,
) -> dict[str, Any]:
    """The request body, containing only what the config asked for.

    Separated from the call so the whole parameter surface can be asserted on
    without a network: which fields are present matters as much as their values,
    and "absent" is a real choice here rather than an oversight.

    `tool_choice` names the one tool the call must use; a forced choice with no
    tool list is refused by `server_common.forced_tool`.  `thinking` overrides
    the model's configured `compat.thinking` for this call alone — the decision
    calls disable it — and leaves the config's value on every ordinary turn.

    **The override applies when the model reasons natively or asks for thinking
    explicitly**, and on this wire that is either flag: `reasoning: true` asks
    a model that thinks natively, and `compat.thinking: enabled` asks
    explicitly whatever `reasoning` says (`thinking_parameter` reads the field,
    not the flag).  Keying on `reasoning` alone left an explicitly-enabled
    model sending `thinking` **and** a forced `tool_choice`, which a thinking
    endpoint answers 400 to — the decision calls' one job.  **`compat.thinking:
    omit` is respected**: the operator has said this gateway rejects the field,
    and a per-call override has no business reopening a hatch they closed.  A
    model that reasons natively with no `compat.thinking` does get an explicit
    `disabled` — that is how a thinking endpoint is told not to think for a
    forced call — and one that neither reasons nor asks for thinking is sent no
    field at all.
    """
    if (
        thinking
        and settings.thinking != "omit"
        and (settings.reasoning or settings.thinking == "enabled")
    ):
        settings = replace(settings, thinking=thinking)
    if temperature is not None:
        settings = replace(settings, temperature=temperature)
    forced_tool(tools, tool_choice)
    request: dict[str, Any] = {
        "model": settings.model,
        "messages": to_provider_messages(messages, reasoning=settings.reasoning),
        "stream": True,
    }
    if tools:
        request["tools"] = [t.to_wire() for t in tools]
        if tool_choice:
            request["tool_choice"] = {
                "type": "function",
                "function": {"name": tool_choice},
            }
    if settings.stream_usage != "omit":
        # An OpenAI extension.  Some compatible servers reject it with a 400,
        # and `compat.stream_usage: omit` is the switch for those — per model,
        # because whether the field is accepted is a fact about the endpoint and
        # not about this process.  Sending it stays the default: without it the
        # provider reports no token counts at all, which is what the status bar
        # and the turn's own record are reading.
        request["stream_options"] = {"include_usage": True}

    # Only what was configured.  A gateway that rejects a temperature it did not
    # ask for is a real thing, so `None` means "say nothing", not "use 0.7".
    if settings.temperature is not None:
        request["temperature"] = settings.temperature
    if settings.top_p is not None:
        request["top_p"] = settings.top_p
    if settings.max_tokens is not None:
        request["max_tokens"] = settings.max_tokens

    thinking_block = thinking_parameter(settings)
    if thinking_block is not None:
        # **`extra_body`, because the SDK's typed surface has no `thinking`.**
        # `chat.completions.create` accepts no such keyword, so passing it at the
        # top level raises a `TypeError` here before anything is sent — on every
        # call, with a message about a keyword rather than about the model.
        # Through `extra_body` the configured value reaches the wire: a gateway
        # that accepts the field gets it, and one that does not answers in its own
        # words.  The Anthropic adapter routes `sampling` the same way.
        request["extra_body"] = {"thinking": thinking_block}
    return request


def translate(event: Any) -> list[ProviderEvent]:
    """Turn one SDK stream chunk into provider events.

    Pure, and takes `Any` rather than the SDK's chunk type on purpose: it reads
    only the handful of attributes it needs, which keeps it testable against
    hand-built objects while still working with the real ones.

    Returns a *list* because one chunk can carry several things at once: the
    last content chunk usually arrives together with the finish reason, and
    usage arrives on a chunk of its own.
    """
    events: list[ProviderEvent] = []

    # Usage is read *before* the choices branch, and the ordering is the point.
    # OpenAI sends token counts on a trailing chunk whose `choices` list is
    # empty; DeepSeek attaches them to the final chunk that still carries a
    # choice.  Reading usage only in the empty-choices case reports zero tokens
    # against a real DeepSeek endpoint.
    usage = _usage(getattr(event, "usage", None))
    if usage is not None:
        events.append(Chunk(usage=usage))

    choices = getattr(event, "choices", None) or []
    if not choices:
        return events

    choice = choices[0]
    delta = getattr(choice, "delta", None)

    thinking = _reasoning(delta)
    if thinking:
        events.append(Chunk(thinking=thinking))

    deltas: list[ToolCallDelta] = []
    for call in getattr(delta, "tool_calls", None) or []:
        function = getattr(call, "function", None)
        deltas.append(
            ToolCallDelta(
                index=getattr(call, "index", 0) or 0,
                # Present only on the first fragment for an index; the
                # accumulator keeps the first non-empty value it sees.
                id=getattr(call, "id", None),
                name=getattr(function, "name", None),
                arguments_delta=getattr(function, "arguments", None) or "",
            )
        )

    legacy = getattr(delta, "function_call", None)
    if legacy is not None and not deltas:
        # **The deprecated spelling of the same call, translated rather than
        # dropped.**  `function_call` is what the API streamed before
        # `tool_calls` existed — one call, no index, no id — and a gateway that
        # still speaks it carries the model's *whole* tool call there.  Reading
        # only `tool_calls` would make the call vanish: no tool ran, the turn was
        # recorded as a plain answer, and nothing said a call had been made.
        #
        # Translated rather than named, because the field is legible: it holds
        # what `tool_calls[0].function` holds, index 0 is the only index the
        # one-call form had, and the missing id is synthesised by the accumulator
        # (`ToolCallAccumulator.complete`).  `tool_calls` wins where a gateway
        # sends both: reading both would dispatch the same call twice.
        deltas.append(
            ToolCallDelta(
                index=0,
                name=getattr(legacy, "name", None),
                arguments_delta=getattr(legacy, "arguments", None) or "",
            )
        )

    text = getattr(delta, "content", None) or ""
    # **A refusal is the model's answer here.**  The chat-completions protocol
    # carries it on `delta.refusal` with `content` null, and reading only the
    # content made a refusal an empty answer — the loop fails the turn saying
    # the provider said nothing, which is the confident negative SDD §6.3
    # forbids.  Appended rather than replaced: a provider that streams both
    # has spoken the answer in two channels.
    refusal = getattr(delta, "refusal", None)
    if isinstance(refusal, str) and refusal:
        text += refusal
    if text or deltas:
        events.append(Chunk(text=text, tool_call_deltas=tuple(deltas)))

    finish = getattr(choice, "finish_reason", None)
    if finish:
        reason = str(finish)
        if reason == "function_call":
            # **The deprecated spelling of "the model called a tool".**  The
            # Anthropic and Responses adapters both report `tool_calls`, and a
            # caller comparing backends must not be told a different story.
            reason = "tool_calls"
        events.append(Finish(stop_reason=reason))

    return events


#: Field names a gateway may put reasoning in.  There is no standard one —
#: `reasoning_content` is DeepSeek's and the most common, but the others are in
#: use, and a gateway whose spelling is not on this list produces reasoning the
#: transcript silently never shows.  Silent is the problem: nothing errors, the
#: answer is correct, and the only symptom is a line that should have been
#: there.  So a delta carrying a field this adapter does not recognise is
#: *named* — once per process, per set of names, so a busy stream logs it once
#: rather than once per token.
_REASONING_FIELDS = ("reasoning_content", "reasoning", "thinking")

#: Field-name sets already reported as unrecognised.  Keyed by the set so a
#: gateway that later changes which unknown field it sends is reported again,
#: and so the warning costs one line rather than one per streamed token.
_reported_unknown_fields: set[tuple[str, ...]] = set()


def _reasoning(delta: Any) -> str:
    """Read whatever reasoning field this gateway used, if any.

    Also looks in the model's `extra` fields, because an SDK that does not know
    a name puts it there rather than dropping it — which is how a field that IS
    present ends up invisible to `getattr`.

    **And it says so when it finds one it does not recognise.**  `_REASONING_FIELDS`
    is a list of spellings, not of all spellings, so a gateway using a fourth
    one streams reasoning that reaches the transcript never — invisibly, because
    nothing errors and the answer is still correct.  Logging the unrecognised
    names once makes that gateway findable from the log instead of from a reader
    noticing the missing line (SDD Appendix C: an unreadable value must not be a silent
    absence).
    """
    for field in _REASONING_FIELDS:
        value = getattr(delta, field, None)
        if isinstance(value, str) and value:
            return value

    extra = getattr(delta, "model_extra", None)
    if isinstance(extra, dict):
        for field in _REASONING_FIELDS:
            value = extra.get(field)
            if isinstance(value, str) and value:
                return value
        unknown = tuple(sorted(key for key in extra if key not in _REASONING_FIELDS))
        if unknown and unknown not in _reported_unknown_fields:
            _reported_unknown_fields.add(unknown)
            logger.warning(
                "reasoning may be dropped: this delta carried field(s) %s, and "
                "this adapter reads reasoning from %s only — a gateway's own "
                "spelling for it is invisible here",
                ", ".join(unknown),
                ", ".join(_REASONING_FIELDS),
            )
    return ""


def _usage(raw: Any) -> Usage | None:
    """Read token counts off a usage object, or None when there is not one.

    **The cache breakdown is read from wherever the gateway puts it**, and the
    two spellings are one fact.  OpenAI-compatible servers report the cached
    prefix as `prompt_tokens_details.cached_tokens` (and, where the gateway
    prices a write, `cache_write_tokens`); DeepSeek reports the same number at
    the top level as `prompt_cache_hit_tokens`.  The SDK keeps a field it does
    not model in `model_extra`, where `getattr` still answers — measured
    against `openai` 3.24.

    `cached_tokens` is already inside `prompt_tokens` on this wire, so the
    breakdown is recorded as `Usage`'s own rule says: parts, not additions.
    """
    if raw is None:
        return None
    details = getattr(raw, "prompt_tokens_details", None)
    cached = int(getattr(details, "cached_tokens", 0) or 0)
    written = int(getattr(details, "cache_write_tokens", 0) or 0)
    if not cached:
        cached = int(getattr(raw, "prompt_cache_hit_tokens", 0) or 0)
    return Usage(
        prompt_tokens=int(getattr(raw, "prompt_tokens", 0) or 0),
        completion_tokens=int(getattr(raw, "completion_tokens", 0) or 0),
        cache_read=cached,
        cache_creation=written,
    )


def _make_streamer() -> Streamer:
    """The adapter for one process — every provider that speaks this wire.

    **It reads the config on every call**, through `LiveProviders`, so a
    provider added while this process is up is reachable without a restart.
    The SDK client is created on first use, not here: the API key is resolved at
    that moment, so a server that never receives a call never opens the OS
    keyring, and constructing a client outside a running event loop is not
    always safe.
    """
    return sdk_streamer(
        api=API,
        server_name=SERVER_NAME,
        sdk_client=sdk_client_factory("openai", "AsyncOpenAI"),
        build_request=build_request,
        start=lambda client, request: client.chat.completions.create(**request),
        # `translate` is a pure function of one event on this wire, so the
        # factory hands back the same callable every time.
        translator=lambda: translate,
    )


def build_server(*, streamer: Streamer | None = None):
    """Build the MCP server.  `streamer` is injectable for tests."""
    return build_backend_server(
        name=SERVER_NAME, streamer=streamer, make=_make_streamer
    )


def main(argv: list[str] | None = None) -> int:
    """Entry point for the `slife2-llm-openai` console script."""
    return serve_backend(
        argv, api=API, server_name=SERVER_NAME, build=build_server, logger=logger
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
