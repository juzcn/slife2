"""The tool registry: what the loop can call, and what happens when a call fails.

This is the loop's *vocabulary* for tools and nothing more — `Tool` is a spec
and a function, `ToolRegistry` looks one up and runs it, and both are unaware
that anything is served over a socket.  The tools themselves live where they are
served: whatever server the toolhub reaches, our plugins and somebody else's
alike.  That split is deliberate — `loop.py` imports this module, and the loop
must not import a server.

The registry's one interesting property is that :meth:`ToolRegistry.execute`
**never raises a tool failure**.  A tool that fails produces error *text*, which
is handed back to the model as the tool's result.  That is deliberate: the model
can read "unknown tool 'wether'" and correct itself, where an exception would
end the turn and lose the conversation's thread.  The error path is a feedback
channel, not a failure mode.

**A harness failure is not a tool failure.**  The one thing that does escape is
`UnreadableAnswer`, the type a hub from another build raises; it must fail the
turn rather than be read as a tool that said no (SDD Appendix C).

One kind of tool, and four questions
------------------------------------
**There is one kind of tool here** — a name, a schema and a body — and one thing
that varies about it, which is who calls it:

* a **model tool** is one the model chooses: it reads the spec and calls it;
* a **harness tool** is LLM-visible and **auto-invoked** — both halves are
  load-bearing.  *Auto-invoked* is what makes it one: the
  machinery calls it on the model's behalf, at a moment the machinery decides,
  and it would be called whether or not the model ever chose it.  *LLM-visible*
  is why there are so few: the call is written into the conversation as a pair,
  and a pair has to name a tool the request declares.  **There are four**,
  `_func_tool_unload`, `_check_new_input`, `_turn_compact` and
  `_context_rebuild`, and that is the whole class.  The last two are the ones
  whose model call is *wanted* as well as harmless: a turn that sees its own
  context filling may ask for the same compaction the harness would have asked
  for at the next threshold, and a turn that sees an unrelated message arrive
  may ask for the history to be rebuilt around it.

**And the guard has to be there, because there is nowhere else for it to be.**  A
pair has to name a declared tool, so a harness tool is in the model's list, where
the model sees it — and nothing can stop it being called: a provider hands us a
tool call and the only refusal this system has is a tool that answers.  So the
class is not protected by forbidding the call, and cannot be.
**A harness tool has to be harmless when the model calls it, or it cannot be
one.**

That is a condition, not an invitation.  Each of the first two is the
*machinery's* move, made at a moment the machinery knows is the right one, and a
call from the model is not wanted — the boundary is how a message is meant to
arrive.  What the design guarantees is only that the unwanted call is not a
damaging one:
`_func_tool_unload` refuses the names in `tool_load.autoload` and can otherwise
only shorten the model's own list, and `_check_new_input` hands over a message
the next boundary would have handed over anyway, so a call from the model is
the same thing sooner rather than something new.  `_turn_compact` and
`_context_rebuild` are the cases where the model's call is the point: there is
no boundary the harness alone knows better, and each edits a view the record
keeps.  The compaction hides messages from the rest of the turn; the rebuild
changes only the historical selection, never the turn running (it has no id
yet), and a dropped turn is still in the log for a later rebuild to recall.
When the harness invokes one of them, a helper named `__<tool>_helper` asks the
decision model for the call's arguments — the helper is the harness's, and the
agent never sees it; a model that writes its own selection is filling the same
schema, which is what keeps either call an edit rather than a deletion.  A tool
that *would* do damage there is not protected from being one; it is simply not
one — it stays undeclared, which is what the audience gate is for.

A leading `_` is the mark on those two names (:data:`HARNESS_PREFIX`) and, more
widely, on any name that is the machinery's rather than the model's — it is a
convention about names, not a definition of the class.  It is on the *name*
because names are what the askers hold: the catalogue holds one in a query, the
TUI reads one out of a rebuilt message, and the loop mints one for a pair.

A tool the *harness* calls and the model never sees is not one of these — it is
an API, like `send_message` for the TUI or `restore` and `rebuild` for the agent
server.  It needs no mark, no place in the model's list and no pair, because
nothing about it is written into a conversation.

**Four facts hang off a tool, and each is asked in exactly one place.**  The
first is the one the mark answers; the mistake to avoid is reading it as an
answer to the other three:

* **who calls it** — :data:`HARNESS_PREFIX`;
* **may the model be given it** — `slife2.libs.plugin.audience` for ours, and the operator's
  config for everybody else's;
* **may the model unload it** — `tool_load.autoload`;
* **does a screen draw it** — `slife2.tui.restore`.

The middle two do line up with the mark for the tools the harness writes *pairs*
with — a pair has to name a tool the request declares, so those names are in the
model's list and are protected from being unloaded — but that is a consequence
of the pair rule and not the meaning of the mark.  `skill_use` is not a harness
tool and is protected the same way; `_check_new_input` is one, and its answer is
the message it delivers — from whatever channel: a person's, a peer's, a
subagent's.  The screen draws it as the same harness note (`MessageCutIn` live,
`slife2.tui.restore` rebuilt) that every machinery-written pair's answer wears.

**Every pair the machinery writes is visible to the person.**  The answer is a
note in the transcript — the compaction's count, the trim's names that left, and
a cut-in's message, the delivered words from whatever channel.  A model's own
call to any harness tool, `_check_new_input` included, keeps its own call id
(`HARNESS_CALL_PREFIX`) and is an ordinary tool panel: the call is the model's;
the note is the machinery's.  The one finish that adds no line is the
machinery's own `_check_new_input`: its answer is the delivered message, whose
line is `MessageCutIn`.  A harness tool added later is visible without a drawing
change: the screen reads the id class, not a case per name.

**And three arguments no tool declares.**  `_timeout`, `_async` and `_approve`
are read off every call and stripped before dispatch — the one part of this
module that is about the *call* rather than about the tool, and the reason it is
here rather than in the loop is that their names are vocabulary while their
rules are a contract the model reads in the prompt.  What *enforces* them lives
elsewhere: the approval gate and the clock in `slife2.libs.turn.loop`, the background in
`slife2.libs.harness.async_tasks`.  The section comment above :class:`Meta` is where the
three are argued.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from slife2.libs.turn.messages import ToolCall, ToolSpec

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolAnswer:
    """One tool's answer: the model's text, whether it failed, and a surface.

    `surface` is opaque to the loop; `blocking` says the call must wait for the
    user's action.  A tool that produces neither returns `ToolAnswer(text, ok)`
    and behaves exactly as before — which is what keeps the surface contract an
    addition rather than a second result path.

    `media` is the non-text content blocks the tool returned as
    `attachments.media_item` descriptors.  They ride beside the text to the
    agent's media handler, which decides whether the turn's model can receive
    them as conversation attachments.
    """

    text: str
    ok: bool = True
    surface: dict[str, Any] | None = None
    blocking: bool = False
    media: tuple[dict[str, Any], ...] = ()


#: How a tool is implemented: arguments in, and **the answer** out — text, or an
#: object this layer says as JSON (`as_tool_text`).  An object rather than text
#: serialised at the tool is the convention for everything the model reads, and
#: it is one *place* rather than each tool's own `json.dumps`: a function that
#: answers a `dict` is a function whose fields a reader can check, and the
#: rendering is a fact about the model's message rather than about the tool.
#:
#: A refusal is raised (`ToolFailed`), because a call that did not do what was
#: asked is a *failure* the transcript and the window both branch on, and text
#: returned as if it were an answer is a success they would have to un-believe.
ToolFunc = Callable[[dict[str, Any]], Awaitable[str | dict[str, Any] | ToolAnswer]]

#: What the catalogue says about a name a request did not carry.
#:
#: **Three answers, because "not in the list" is not "not on the machine".**  A
#: name can be absent for a reason that heals by itself: the hub merges each
#: source's tools into the catalogue in turn, and a session's first turn can run
#: while that pass is still writing.  A boolean made that case look like a
#: capability this machine lacks, and the model went searching for a tool it was
#: about to have — `starting` is the answer that says "ask again".
#:
#: The words are the registry's, not the wire's: the hub answers
#: `{"exists": bool, "starting": bool}`, and `slife2.clients.toolclient` is
#: where the pair becomes this one value.
CatalogueAnswer = Literal["present", "missing", "starting"]

#: The catalogue holds a row under the name — loaded or not; loading is what
#: `func_tool_load` is for.
CATALOGUE_PRESENT: CatalogueAnswer = "present"
#: No row, and nothing in flight that could add one: this machine does not offer
#: the name.
CATALOGUE_MISSING: CatalogueAnswer = "missing"
#: No row *yet* — a source is connecting or the catalogue is being written, so
#: the same call may succeed a second later.
CATALOGUE_STARTING: CatalogueAnswer = "starting"


def as_tool_text(answer: Any) -> str:
    """One tool answer, as the text a model's message carries.

    **The one renderer**, and it has three callers that used to have two
    spellings between them: the loop (`ToolRegistry.execute`, which is what a
    tool *this* process runs answers through), the hub's own tools (`call_tool`,
    which is the same question one process over) and the two LLM adapters
    (`slife2.plugins.llm.server_common.render_tool_result`, which builds a
    request field by field).  Two spellings of it were two chances for one of
    them to answer `""` for a result that was not already a string — beneath a
    comment saying a non-string result is a bug upstream — which is how a
    tool's whole output once vanished from a request with nothing said.

    `None` is the empty string rather than the text `"null"`, which is a result
    that is not there; everything else is JSON, and **an object the encoder does
    not know fails here rather than becoming its `str`**: every tool that
    crosses MCP is JSON already, and the in-process bodies answer primitives,
    so an unserialisable answer is a tool body's defect — rendered as
    `PosixPath('/tmp/x')` it would be a plausible answer nobody is told is
    wrong.  `ToolRegistry.execute` reports the `TypeError` as the model's error
    result.  **The one rewrite is a lone surrogate**, on the string path too: a
    provider's JSON can hand us one in an argument, it is not encodable as
    UTF-8, and passing it through made the next request fail on the transport
    rather than render.

    **`ensure_ascii=False`, and then a real UTF-8 encode.**  `True` would escape
    every character outside ASCII — a note written in Chinese would reach the
    model as six characters per word, and be *counted* that way against
    `tool_result.bytes`, which is a bound this system spends on purpose and not
    on escapes.  The `backslashreplace` is the half that keeps the choice safe:
    a lone surrogate becomes the `\\uXXXX` escape it would have been, which is
    text the model reads and a request that is still sendable.
    """
    if answer is None:
        return ""
    text = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


#: The mark of a harness tool — a name the machinery calls rather than one the
#: model chooses.  Spelled once because four modules ask about it, and the
#: module docstring is where the four questions it does *not* answer are listed.
HARNESS_PREFIX = "_"

#: The trim, by name.  The one `_`-prefixed tool the *model* also sees, because
#: the trim is written into the conversation as a tool pair and a pair has to
#: name a tool the request declares (the module docstring's exception).
#:
#: **Spelled once, because the two ends are a hop apart.**  The agent server
#: calls it (`slife2.clients.toolclient`) and the hub serves it (`slife2.plugins.toolhub.server`), and
#: each used to carry its own copy of the string: a rename on one side would
#: have been a trim that stopped working with a log line and nothing else.
FUNC_TOOL_UNLOAD = "_func_tool_unload"

#: The cut-in's tool, by name.
#:
#: **Spelled here for `FUNC_TOOL_UNLOAD`'s reason, and one more reader.**  Three
#: places hold this string now: the agent server serves it, the loop writes the
#: pair under it, and the display that rebuilds a transcript recognises it so a
#: message that cut in is drawn as the harness note the pair's answer is rather
#: than as a tool panel.
#: A second spelling would be a rename that left one of the three behind.
CHECK_NEW_INPUT = "_check_new_input"

#: The tool an image comes in by, by name.  Here beside `CHECK_NEW_INPUT` so the
#: names that act on a live conversation are spelled in one place.
ATTACH_IMAGE = "attach_image"

#: The turn's own compaction, by name.
#:
#: **One of the two harness tools whose model call is a second trigger rather
#: than an accident.**  The agent server calls it when a turn's measured context
#: crosses `agent.compact_at`, and the model may call it itself: the tool is
#: declared, a provider can hand us the call, and the call does exactly what the
#: harness's would have done.  Spelled once for `CHECK_NEW_INPUT`'s reason — the
#: agent server serves it, the task serves its own body, and the loop writes the
#: pair under it.
#:
#: **And one of the two tools a decision call is made for.**  The harness asks
#: its helper (`TURN_COMPACT_HELPER`) for the selection — the same tool, forced,
#: over the live view — and calls `_turn_compact` with it; the tool body asks
#: nothing.  The decision call costs a second model call, logged by the model
#: server under `kind=compactor` and not added to the turn's own bill;
#: `_context_rebuild`'s decision is the same arrangement under `kind=decision`.
TURN_COMPACT = "_turn_compact"

#: The two argument-assembly helpers: the harness's way of asking the decision
#: model for a parameterized harness tool's arguments.
#:
#: **`__` marks a helper as agent-invisible.**  A helper is not a harness tool:
#: the agent never sees it in its tool list (the audience gate keeps an
#: unmarked tool off the model's side — see `slife2.libs.plugin.audience`), no
#: pair is written under its name, and its instruction never enters the
#: conversation.  The harness calls it before the automatic call to assemble
#: `_context_rebuild`'s `keep`/`recall` or `_turn_compact`'s `compact`, and
#: writes the tool's own pair with what it returned.
#:
#: **A helper's only failure is its own LLM call failing.**  When that happens
#: the harness still writes the tool's pair — the failure counts against the
#: tool the agent knows — and its result is `argument assembly failed:
#: <reason>`; the tool is not executed.  Arguments the model did return are
#: passed to the tool as they are: a selection the tool cannot read is the
#: tool's error, where the model's own call is checked too.
CONTEXT_REBUILD_HELPER = "__context_rebuild_helper"
TURN_COMPACT_HELPER = "__turn_compact_helper"

#: The model-facing description of `_turn_compact`, and the decision call's
#: tool description — **one text for both callers**, for `CONTEXT_REBUILD_TEXT`'s
#: reason.  **The rules are the schema's** (`slife2.libs.turn.context.LIVE_REPLY`):
#: the model's own call sees this description and the parameters, never the
#: template.
TURN_COMPACT_TEXT = (
    "Drop messages from the view the turn running's later calls are sent. The "
    "answer says how many left the view and the view's estimated `message "
    "tokens`; the record and the live list keep every one, and the next turn "
    "starts from the full conversation. `_context_rebuild` edits the durable "
    "context instead."
)

#: The durable counterpart of `_turn_compact`: the tool that edits the
#: **historical turns** the conversation is made of.  `_turn_compact` hides
#: messages from the turn's view — historical or current — and forgets them at
#: the turn's end; this drops and recalls turns in the live context itself, and
#: the selection is what the conversation comes back to.  The turn running is
#: never touched — it has no id yet — so it is carried verbatim while the
#: history is rebuilt.
CONTEXT_REBUILD = "_context_rebuild"

#: The model-facing description of `_context_rebuild`, **one text for both
#: callers**: the model in a turn (which may call it with a selection of its
#: own) and the decision call (which is forced to fill the same selection).
#: A call with no selection is refused in both cases; the task, the decision
#: order and the field rules are the schema's (`slife2.libs.turn.context.RECALL_REPLY`).
CONTEXT_REBUILD_TEXT = (
    "Rebuild the conversation's live context — the historical turns this turn "
    "runs on. The answer reports `keep in hand K/M`, `recalled R/O`, "
    "`final keep F` and the context's estimated `message tokens`; a selection "
    "that cannot be applied is the tool's error, with its reason."
)

#: The recall screen's forced tool: **not a tool of the agent's turn.**  It is
#: not declared in the tool list the agent runs with and the agent never calls
#: it; the decision model sees its name, description and schema only in the
#: screen call's forced tool spec, as the provider's forced choice requires.
#: It is the internal structured call `_context_rebuild` makes after the recall
#: funnel — the second keep over the complete context (the turns kept in hand
#: and the recalled ones, in time order), answering an explicit `keep.turn_ids`
#: list (`[]` keeps none); that keep is authoritative.  Its call is consumed
#: inside the context plugin (nothing is written into the conversation), so it
#: needs
#: no audience mark, no place in the agent's list and no pair; the name,
#: description and schema exist to make the provider's forced call structured.
RECALL_SCREEN = "_recall_screen"

#: The description of the recall screen's forced call; the field rules are the
#: schema's (`slife2.libs.turn.context.SCREEN_REPLY`).
RECALL_SCREEN_TEXT = (
    "Keep the turns the current work truly needs from the complete context — "
    "the turns kept in hand and the recalled ones, in time order. The answer "
    "is the final keep: a turn it does not name is left out."
)

#: The model's own read of how full its view is, and the threshold it will be
#: compacted at.  **A read, not a decision tool**: nothing calls it but the
#: model, it has no automatic pass, and its answer writes nothing.  The figure
#: is the provider's own measurement, the one the status bar and the automatic
#: pass read; the reports' `~` figures cover the views no call has measured.
CONTEXT_USAGE = "context_usage"

#: The model-facing description of `context_usage`: when to ask.  A call takes
#: no arguments, so the description is the whole of its interface.
CONTEXT_USAGE_TEXT = (
    "Report the last model call's measured token usage — the whole request, "
    "tool schemas included — its share of the prompt budget, and the fraction "
    "at which the harness compacts automatically. Call it when deciding "
    "whether to run `_turn_compact` early."
)

#: **The tools that act on a live turn's own message list.**  They are the five
#: the agent server serves against its loop: the cut-in takes a queued message,
#: the attachment injects a part into the turn's last user message, the
#: compaction hides messages from the view the rest of the turn runs on, the
#: rebuild edits the historical turns around the turn, and the usage read
#: reports the view's estimate against the turn's own budget.  A server that
#: runs a turn of its own on the same conversation id — an agent task — must
#: serve them against *its* list instead, because the id alone cannot tell the
#: two loops apart (`slife2.plugins.agent_task.server`).
LIVE_CONVERSATION_TOOLS = frozenset(
    {CHECK_NEW_INPUT, ATTACH_IMAGE, TURN_COMPACT, CONTEXT_REBUILD, CONTEXT_USAGE}
)

#: What a tool call that never produced an answer is recorded as.  **One
#: spelling, two producers**: the loop completes a batch an interruption cut
#: short with it (`AgentLoop.run_turn`), and a rebuilt list repairs an orphaned
#: call with it (`slife2.libs.turn.context.consistent`).  The model reads it as
#: the call's answer, so the two must not describe one interruption two ways.
#: It is written as a plain sentence, because a person reads this transcript
#: too.
INTERRUPTED = "(Tool execution interrupted)"


def is_harness(name: str) -> bool:
    """Whether a tool name is the harness's rather than the model's.

    Takes a name and not a tool, because the mark is on the name and names are
    what the askers hold: the catalogue stores them, the TUI reads one out of a
    rebuilt message, and the loop mints one for a pair.
    """
    return name.startswith(HARNESS_PREFIX)


#: The prefix of a call id the harness minted.
#:
#: **The id is what tells a machinery-written pair from a model's own call to
#: the same tool**, because the tool name cannot: the model may call any
#: declared harness tool, and its call carries its own provider id.  One
#: spelling because two ends read it — the loop mints it (`harness_call`) and
#: the transcript uses it to decide whether a harness tool's answer is a line
#: the person sees (`slife2.tui.draw`, `slife2.tui.restore`).
HARNESS_CALL_PREFIX = "_harness_"


def is_harness_call(call_id: str) -> bool:
    """Whether a tool call is one the harness wrote rather than the model."""
    return call_id.startswith(HARNESS_CALL_PREFIX)


# ── The three per-call meta-parameters ────────────────────────────────────────
#
# **Every function tool takes three arguments it does not declare.**  `_timeout`
# says how long this one call may take, `_async` says to run it in the
# background, and `_approve` says to ask the operator first.  They are schema
# fields so a model reading one tool's arguments finds them; the shipped prompt
# states the shared rules once, and the section below says why both halves are
# short.
#
# **They are reserved names, and they are read off every call.**  A tool that
# genuinely wanted an argument called `_timeout` cannot have one — the loop
# pops all three before dispatch, unconditionally, because a name that is
# sometimes a meta-parameter and sometimes a business argument is a name no
# reader could interpret.  The leading underscore is the same mark
# `HARNESS_PREFIX` is, for the same reason: these are the machinery's names,
# and the model only ever *writes* them.
#
# **The strip is a copy and never an edit.**  The call the model made is what
# goes back into the conversation and out to the provider on the next request
# (`Message.to_wire`), so what the *tool* is dispatched with and what the
# *history* keeps are two dicts, and the second one still carries all three.
# Removing them from history would be rewriting what the model said.

#: Seconds; how long this one call may take.  **A positive, finite number, or
#: the call is not run**: zero, a negative, text and `inf` all fail it with a
#: sentence the model reads (`read_timeout`).  Omitted means nobody asked, and
#: the tool's own default governs.
TIMEOUT_PARAM = "_timeout"

#: Truthy; run the call in the background and answer a task id instead of a
#: result (`slife2.libs.harness.async_tasks`).
BACKGROUND_PARAM = "_async"

#: Truthy; ask whoever is watching before running the call (`slife2.libs.turn.loop`).
APPROVE_PARAM = "_approve"

#: All three, for the one place that strips them.
META_PARAMS = (TIMEOUT_PARAM, BACKGROUND_PARAM, APPROVE_PARAM)

#: What the three look like **on the schema of every function tool the model is
#: handed**.
#:
#: **Short, because the shipped prompt says the shared rules once.**  These
#: descriptions ride on every loaded tool's schema, so they are the largest
#: repeated text a request carries; the prompt's tool guide carries the
#: cross-tool semantics, and each schema keeps only what a reader of that tool's
#: arguments needs.  They still state what a call can trip on — a positive,
#: finite number of seconds, the task id a background call answers with —
#: because an operator's own `system_prompt` may not include the guide.  The
#: three are optional everywhere, so nothing a tool declares has to change, and
#: the loop strips all three before dispatch (`split_meta`).
META_PROPERTIES: dict[str, Any] = {
    TIMEOUT_PARAM: {
        "type": "number",
        "description": "Seconds this call may take; a positive, finite number.",
    },
    BACKGROUND_PARAM: {
        "type": "boolean",
        "description": (
            "Run this call in the background; the call answers with a task_id "
            "and the result arrives later."
        ),
    },
    APPROVE_PARAM: {
        "type": "boolean",
        "description": "Ask before running this call.",
    },
}

#: What an `org` profile's tools advertise: the same three, with `_approve`
#: widened to the three shapes a post-aware model may write.  **The classic set
#: is the default**, so a machine without `organization:` advertises exactly
#: the schema it did before.
META_PROPERTIES_ORG: dict[str, Any] = {
    **META_PROPERTIES,
    APPROVE_PARAM: {
        "description": (
            "Ask before running: true asks the local window; a post name asks "
            "that post; {post, class} also declares the action's class."
        ),
        "anyOf": [
            {"type": "boolean"},
            {"type": "string"},
            {
                "type": "object",
                "properties": {
                    "post": {"type": "string"},
                    "class": {"type": "string"},
                },
                "required": ["post", "class"],
                "additionalProperties": False,
            },
        ],
    },
}


def advertised(
    spec: ToolSpec, *, meta_properties: Mapping[str, Any] = META_PROPERTIES
) -> ToolSpec:
    """A tool's schema as the model is given it: its own, plus the three.

    **Kept apart from `Tool.spec` rather than merged into it**, and the split is
    load-bearing: `declares_timeout` reads the tool's *own* declaration to decide
    who enforces a deadline, so a `_timeout` hiding in that view would make
    every function tool look like one that declares its own bound.  One view is
    what the tool says about itself; this one is what every function tool is
    also offered.

    **The set is the conversation's, not the library's.**  A classic profile
    advertises the boolean `_approve` it always did; an `org` profile passes
    `META_PROPERTIES_ORG`, whose `_approve` also names a post and a class.
    """
    # **A harness tool takes none of the three.**  The machinery calls these
    # (`_check_new_input`, `_func_tool_unload`) and the design says a harness
    # tool's meta-parameters do nothing; advertising them invited a model to
    # background `_check_new_input`, which took a message outside any foreground
    # call and let whichever call happened to be running wear its cut-in.
    if is_harness(spec.name):
        return spec
    parameters = dict(spec.parameters)
    properties = dict(parameters.get("properties") or {})
    # The tool's own descriptions win a name collision, and there is no such
    # collision to have: the three are reserved (`META_PARAMS`), so a tool that
    # declared one would have it popped before dispatch and never see it.
    properties.update(
        {
            name: field
            for name, field in meta_properties.items()
            if name not in properties
        }
    )
    parameters["properties"] = properties
    parameters.setdefault("type", "object")
    return ToolSpec(name=spec.name, description=spec.description, parameters=parameters)


@dataclass(frozen=True)
class ApprovalRequest:
    """One call's `_approve`: the local window, a post, or a post and a class.

    **The empty post is the local window**, which is the only shape the
    classic profile advertises.  A post name delegates, and a class is what the
    approver's charter maps to `machine` or `human`.
    """

    post: str = ""
    action_class: str = ""

    @property
    def local(self) -> bool:
        return not self.post


@dataclass(frozen=True)
class ApprovalVerdict:
    """What an approval callback answers: granted, refused, or deferred.

    `deferred` is not a denial: the call did not run, but the reason is "not
    decided yet" — an unattended signature request waiting for a person — and
    the model reads `text` to know what to do next.
    """

    approved: bool
    text: str = ""
    deferred: bool = False


@dataclass(frozen=True)
class Meta:
    """What one call's meta-parameters asked for.

    Parsed once per call and carried as this rather than as three loose values,
    because the loop reads all three in one place and passes them on together.
    """

    #: The positive number the model asked for, or None — which means "nobody
    #: said", not "no bound" and not zero.  `bind_timeout` is what turns None
    #: into a decision, and the decision is the tool's own if it declares one.
    timeout: float | None
    #: Run it in the background.  Truthiness, not a strict boolean, and the safe
    #: direction — `"false"` is a string, and backgrounding a call the model
    #: meant to wait for is recoverable where the reverse is not.
    background: bool
    #: The approval this call asked for, or None.  A request is not a boolean:
    #: `post` names who is asked, and `action_class` is what the approver's
    #: charter maps to `machine` or `human`.
    approval: ApprovalRequest | None
    #: Why a `_timeout` that was written cannot be honoured, or None.  A call
    #: with this set is answered by the loop with the sentence and is never
    #: dispatched (`read_timeout`).
    timeout_error: str | None = None
    #: Why a written `_approve` cannot be honoured, or None.  Like a bad
    #: `_timeout`, the call is answered with the sentence and never dispatched;
    #: a typo must not silently become a local approval.
    approval_error: str | None = None


def read_approval(value: Any) -> tuple[ApprovalRequest | None, str | None]:
    """One call's `_approve`, as a request or a sentence saying why not.

    `(None, None)` is "nobody asked".  `true` asks the local window; a post
    name delegates; `{"post": ..., "class": ...}` delegates and declares the
    action's class.  Everything else — a list, a number, an object with a
    missing or unknown key — is refused, and the call is answered without
    dispatch the way a bad `_timeout` is.  The safe direction matters: a shape
    this reader does not understand must not become a local approval.
    """
    if value is None or value is False or value == "" or value == 0:
        return None, None
    if isinstance(value, (list, tuple, dict)) and not value:
        return None, None
    if value is True:
        return ApprovalRequest(), None
    if isinstance(value, str):
        post = value.strip()
        if not post:
            return None, None
        return ApprovalRequest(post=post), None
    if isinstance(value, dict):
        post = value.get("post")
        action_class = value.get("class")
        if not isinstance(post, str) or not post.strip():
            return None, (
                f"{APPROVE_PARAM}: a delegated approval needs a non-empty `post`"
            )
        if not isinstance(action_class, str) or not action_class.strip():
            return None, (
                f"{APPROVE_PARAM}: `class` must be a non-empty string — write "
                f'{{"post": {post!r}, "class": "..."}}'
            )
        extra = set(value) - {"post", "class"}
        if extra:
            return None, (
                f"{APPROVE_PARAM}: unknown key(s) {', '.join(sorted(extra))} — "
                f"a delegated approval takes `post` and `class`"
            )
        return (
            ApprovalRequest(post=post.strip(), action_class=action_class.strip()),
            None,
        )
    return None, (
        f"{APPROVE_PARAM}: {value!r} is not an approval — write true, a post "
        f'name, or {{"post": "...", "class": "..."}}'
    )


def split_meta(arguments: Mapping[str, Any]) -> tuple[dict[str, Any], Meta]:
    """One call's arguments, and what its meta-parameters said.

    The returned dict is a copy without the three reserved names; `arguments`
    itself is untouched, which is what keeps the model's own history intact
    (see the section comment above).

    A `_timeout` that is not a positive, finite number is **not** read as
    "nobody said": it is `Meta.timeout_error`, and the loop answers the call
    with that sentence without dispatching it.  The old reading — treat the
    call as unbounded and log a debug line — ran a tool for longer than the
    model asked, or indefinitely, and told nobody; a number the system cannot
    honour is a bad call, and a bad call is the model's to correct
    (SDD Appendix C: the call is not dispatched, and the error is its answer).

    `_async` keeps its truthy reading.  `_approve` is parsed as a request: a
    boolean asks the local window, a string names a post, an object names a
    post and a class; anything else is `Meta.approval_error`, and the loop
    answers the call without dispatching it.
    """
    rest = {name: value for name, value in arguments.items() if name not in META_PARAMS}
    timeout, timeout_error = read_timeout(arguments.get(TIMEOUT_PARAM))
    approval, approval_error = read_approval(arguments.get(APPROVE_PARAM))
    return rest, Meta(
        timeout=timeout,
        background=bool(arguments.get(BACKGROUND_PARAM)),
        approval=approval,
        timeout_error=timeout_error,
        approval_error=approval_error,
    )


def read_timeout(
    value: Any, name: str = TIMEOUT_PARAM
) -> tuple[float | None, str | None]:
    """A per-call timeout as `(seconds, None)`, or `(None, why it is not one)`.

    `None, None` means "nobody said": the argument absent, or `None`.
    Everything else must be a positive, **finite** number of seconds, and
    anything that is not — zero, a negative, a boolean, text, `inf` — is an
    error the call is answered with instead of being run.

    Zero is included on purpose.  The tool reading `timeout=0` into
    `wait_for(..., timeout=0)` fires *instantly*, and a number the model wrote
    is not the same request as one it left out, so neither "unbounded" nor
    "the default" is an honest reading of it.

    **`inf` is included too**, though it is the one nobody wrote down: `1e999`
    is valid JSON, arrives as `float("inf")`, and used to pass through as a
    bound until `int(inf)` raised `OverflowError` out of a turn.  It is not a
    duration anyone can honour, so it is refused like any other unreadable
    value.
    """
    if value is None:
        return None, None
    # **A number, and nothing that merely spells one.**  `float("5")` is 5.0,
    # but text is not a duration: SDD §7.7 says a `_timeout` written as text
    # fails the call, and accepting the numeric strings too would make the
    # contract's spelling the only thing it rejects.  JSON has one number type,
    # so anything else reaching here is a caller that wrote the wrong shape.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return (
            None,
            f"`{name}` must be a positive, finite number of seconds; got {value!r}",
        )
    try:
        seconds = float(value)
    except OverflowError:
        # An int beyond float range is the integer spelling of the `1e999`
        # above: valid JSON, but not a duration anyone can honour.  Refuse it
        # through the same gate rather than letting the cast die the turn.
        seconds = math.inf
    if not math.isfinite(seconds) or seconds <= 0:
        return (
            None,
            f"`{name}` must be a positive, finite number of seconds; got {value!r}",
        )
    return seconds, None


def declares_timeout(spec: ToolSpec | None) -> bool:
    """Whether a tool takes its own `timeout` argument.

    A property-name check on the schema.  What it decides is who enforces the
    deadline: a tool that declares one enforces it itself (it
    is the only party that knows what it is waiting for), and the loop must not
    wrap it — a second timer is a second answer to one question, and the shorter
    of the two would be the one that fired.
    """
    if spec is None:
        return False
    properties = spec.parameters.get("properties")
    return isinstance(properties, dict) and "timeout" in properties


def bind_timeout(
    arguments: dict[str, Any], spec: ToolSpec | None, asked: float | None
) -> tuple[float | None, str | None]:
    """Put a per-call timeout where the tool that has to honour it will read it.

    Two shapes, and which one applies is `declares_timeout`:

    * **The tool declares `timeout`** — the number is written into its own
      argument and the tool enforces it (the media tools work this way: a render
      says how long it is willing to wait, and the plugin owns the polling).  A
      non-positive request is *removed* rather than forwarded, so the tool's own
      default governs; absence is how a tool hears "use your default".  The
      answer is None: the loop has nothing left to enforce.
    * **The tool does not** — a bare `timeout` the model appended anyway is read
      as the per-call bound and taken out of the arguments, because a tool
      server validates its parameters and would reject the whole call with
      "Unexpected keyword argument" — and a turn that dies over one extra key
      is the worst possible price for a good intention.  The
      answer is the number the loop should enforce, or None when nobody asked.

    Either way `arguments` is what the tool will be dispatched with, and the
    answer is `(bound, error)`: a non-None error means the call must be answered
    with that sentence and not dispatched — a bare `timeout` that is not a
    positive, finite number is read exactly as strictly as `_timeout` is
    (`read_timeout`), because it is the same request in the other spelling.
    """
    if declares_timeout(spec):
        if asked is not None:
            # int(), so a sub-second request truncates — and a request that
            # truncates to 0 is dropped rather than forwarded, because the
            # tools that read this argument document "0 = your default" and one
            # of them would fire instantly on it.
            whole = int(asked)
            if whole > 0:
                arguments["timeout"] = whole
            else:
                arguments.pop("timeout", None)
        elif arguments.get("timeout") is not None:
            # A schema-valid `timeout` that is zero or negative gets the same
            # treatment as `_timeout: 0`: removed, so the tool's default governs
            # instead of a zero that means "instantly".  Text that is not a
            # number is left alone — it is schema-valid, the tool is the party
            # that will read it, and its own complaint is a better answer than
            # this module's guess.
            try:
                bare = float(arguments["timeout"])
            except OverflowError:
                # An int beyond float range keeps its sign; the tool reads the
                # original argument, this only decides whether to drop it.
                bare = math.inf if arguments["timeout"] > 0 else -math.inf
            except (TypeError, ValueError):
                bare = 1.0
            if bare <= 0:
                arguments.pop("timeout", None)
        return None, None

    # **The bare key comes out whatever `_timeout` said**, which is the rule the
    # paragraph above states and the one case that was missing it: popping only
    # when `_timeout` was absent left `timeout` in the arguments of a call that
    # wrote both, and this tool does not declare it — so the call died on
    # "Unexpected keyword argument" with a bound the model *had* asked for
    # sitting right there.  `_timeout` is the harness's own spelling and wins
    # when both are given.
    bare, error = read_timeout(arguments.pop("timeout", None), "timeout")
    if asked is not None:
        # **`_timeout` wins, and a malformed bare key cannot override it.**  The
        # bare key is the same request in the other spelling; once the harness's
        # own spelling is valid, the stray key is stripped and the call runs
        # under the bound the model did ask for.
        return asked, None
    if error is not None:
        return None, error
    return bare, None


class ToolFailed(Exception):
    """A tool that failed *without* anything going wrong inside it.

    The distinction is what the exception's name would have carried.  When a
    tool raises by itself, the class is the useful part of the message —
    `KeyError: 'e'` tells the model which argument it got wrong, and
    `ZeroDivisionError` tells it what to avoid.  But a tool that proxies another
    process has already been *told* it failed, and its own message is the whole
    story: naming this class in front of it would add a word that was never in
    the error and that no model can act on.

    So this is the one exception `ToolRegistry.execute` renders bare, and it
    exists so that "the call failed" can reach the transcript as a failure.  A
    hub-backed tool that returned error text as an ordinary result would show up
    as a success with a discouraging message under it, which is worse than
    either.
    """


@dataclass(frozen=True)
class Tool:
    """A spec the model sees, and the function behind it."""

    spec: ToolSpec
    run: ToolFunc


class ToolRegistry:
    """The loop's view of what it can call."""

    def __init__(
        self,
        tools: list[Tool] | None = None,
        *,
        exists: Callable[[str], Awaitable[CatalogueAnswer]] | None = None,
        acquire: Callable[[str], Awaitable[Tool | None]] | None = None,
        meta_properties: Mapping[str, Any] = META_PROPERTIES,
    ) -> None:
        self._tools: dict[str, Tool] = {t.spec.name: t for t in tools or []}
        #: The meta-parameter schemas this conversation advertises.  The
        #: classic set is the default; the agent server passes the org set for
        #: an `org` profile, so the union is never offered where it cannot work.
        self._meta = dict(meta_properties)
        #: How to ask the catalogue about a name outside this request's list —
        #: the hub's answer, asked only when the model calls such a name.  `None`
        #: is a caller with no hub (a unit test), which keeps the sentence that
        #: covers every cause.
        self._exists = exists
        #: How to make a catalogued name callable when the model named one this
        #: request does not carry.  The callback loads it and answers a `Tool`,
        #: or `None` when the hub will not, which leaves the name to
        #: `_unknown`'s three answers.  `None` is a caller with no hub, like
        #: `exists`.
        self._acquire = acquire
        #: Built once, because `specs` is read at the top of every step of every
        #: turn: augmenting sixty schemas per request would be paying the
        #: per-request tax this design already pays twice (see `META_PROPERTIES`).
        self._advertised: list[ToolSpec] = [
            advertised(t.spec, meta_properties=self._meta) for t in self._tools.values()
        ]

    @property
    def specs(self) -> list[ToolSpec]:
        """What to advertise to the model — every function tool, with the three.

        See :func:`advertised`: what a tool *declares* is `Tool.spec`, and this
        is that plus the meta-parameters every function tool accepts.
        """
        return list(self._advertised)

    def spec_of(self, name: str) -> ToolSpec | None:
        """One tool's schema, or None for a name this registry does not have.

        For the caller that has to read a tool's declaration *before* it runs —
        `slife2.libs.turn.loop` asks whether the tool takes its own `timeout` — and who
        must not guess it from the arguments: a tool nobody declared is not a
        tool that declares nothing.
        """
        tool = self._tools.get(name)
        return tool.spec if tool is not None else None

    async def acquire(self, name: str) -> bool:
        """Make a catalogued tool callable for this request, if the caller can.

        **A name outside the list is not necessarily an unknown tool.**  When
        the hub holds a row for it, the caller's `acquire` callback loads it
        and it is added here, and the loop runs it through the ordinary path.
        The model gets its answer without spending a call on `func_tool_load`,
        and the row's current declaration — the one the tool's own server
        enforces — is advertised from the next request on.

        A callback that returns `None` leaves the name alone: `execute` then
        answers it through `_unknown`, whose three sentences are unchanged.  A
        callback that fails is a hint that could not be asked, the same rule
        `_unknown` follows — the call has already failed, and its explanation
        may not become a turn failure.
        """
        if name in self._tools or self._acquire is None:
            return name in self._tools
        try:
            found = await self._acquire(name)
        except Exception as exc:  # noqa: BLE001 - a hint, not the call
            logger.info("could not acquire %r: %s", name, exc)
            return False
        if found is None:
            return False
        self._tools[found.spec.name] = found
        self._advertised.append(advertised(found.spec, meta_properties=self._meta))
        logger.info("acquired %r for a call outside the request's list", name)
        return True

    async def execute(self, call: ToolCall) -> tuple[str, bool]:
        """Run a call, returning `(result_text, ok)`.

        The two-value form every caller before the surface contract used; the
        whole answer, surface included, is `execute_answer`.
        """
        answer = await self.execute_answer(call)
        return answer.text, answer.ok

    async def execute_answer(self, call: ToolCall) -> ToolAnswer:
        """Run a call, returning `(result_text, ok)`.

        Never raises a *tool* failure.  An unknown name, bad arguments, or a
        tool that throws all come back as `ok=False` with a message a model can
        act on.  The one exception is a harness failure — `UnreadableAnswer`
        from a hub this build cannot read — which is re-raised because it is not
        the model's to act on and must fail the turn (SDD Appendix C).

        **A call whose arguments could not be read is not run at all.**  It
        carries `error` from the hop that decoded it (`ToolCall.from_wire` or
        the LLM server's accumulator), and the tool would otherwise be handed an
        empty dict — defaults the model never chose — so the sentence is the
        answer and the dispatch is skipped (SDD Appendix C: the call is not
        dispatched, and the error is its result).  The *name* is still looked
        up when it is outside the list: a call that named a catalogued tool and
        could not be read wants the catalogue's next step as well, because the
        parse error alone does not tell the model where to go.

        The answer is rendered here rather than by each tool (`as_tool_text`),
        which is what lets a tool answer an object: what a model's message
        carries is text on every wire, and the tool that produced the fields has
        nothing to do with that.
        """
        tool = self._tools.get(call.name)
        if tool is None:
            text, ok = await self._unknown(call)
            return ToolAnswer(text, ok)

        if call.error is not None:
            logger.info("tool call %s was not dispatched: %s", call.name, call.error)
            return ToolAnswer(f"Error: {call.error}", False)

        try:
            result = await tool.run(call.arguments)
            if isinstance(result, ToolAnswer):
                return result
            return ToolAnswer(as_tool_text(result), True)
        except ToolFailed as exc:
            # **INFO, because this is the model's answer and not a fault.**  A
            # refused tool — an unknown name, a missing file, a bad argument —
            # is the model's ordinary feedback loop; the 2026-10 corpus had
            # `no turn 999`, an unknown skill and an empty search at WARNING,
            # where a reader looking for infrastructure faults then had to
            # discount them by hand.  The failure still reaches the model as
            # text, and this line is the trace of it.
            logger.info("tool %s failed: %s", call.name, exc)
            return ToolAnswer(f"Error: {exc}", False)
        except Exception as exc:  # noqa: BLE001 - a tool failure is a message, never an exception
            # **A harness failure is not a tool failure.**  `unreadable` is the
            # distinct type a hub from another build raises; handing it to the
            # model as tool text would hide a version mismatch as an ordinary
            # refusal, which is the "harness failures fail the turn" arm of the
            # register (SDD Appendix C).  Imported here rather than at module
            # scope so loading the loop does not pull the plugin protocol — and
            # FastMCP — into the loop's import graph.
            from slife2.libs.plugin.protocol import UnreadableAnswer

            if isinstance(exc, UnreadableAnswer):
                raise
            # Includes the exception type: "KeyError: 'e'" tells the model which
            # argument it got wrong, where "tool failed" does not.  **This one
            # keeps its traceback**: the model's text carries the exception's
            # name, and the log is the only place the frame it came from is
            # written down.
            logger.warning("tool %s raised: %s", call.name, exc, exc_info=exc)
            return ToolAnswer(f"Error: {type(exc).__name__}: {exc}", False)

    async def _unknown(self, call: ToolCall) -> tuple[str, bool]:
        """The sentence for a call outside the request's list, and `ok=False`.

        **Three causes, three next steps.**  A name the catalogue holds is one
        `func_tool_load` can put back — the budget unloaded it, or the hub
        refused this turn's load — and the load either lands or says why it
        cannot.  A name the catalogue does not hold is a capability this
        machine lacks, and searching for *it* is a dead end: `tool_search`
        finds a tool that does the job instead.  And a name whose row is still
        being written — the
        hub merges one source at a time, and a session's first turn can land
        inside that pass — is one to ask for again in a moment: telling the
        model it does not exist there sends it searching for a name it is about
        to have.  The registry cannot tell them apart from its own list, so it
        asks the hub (`exists`), and the hub's three answers are
        `CatalogueAnswer`'s.

        **The present answer is what `acquire` could not take.**  A catalogued
        name the hub will load runs without reaching here; this is what is left
        for a name the hub refused to load, a row whose declaration cannot be
        served, or a call whose arguments could not be read — and loading is
        how the model reads the refusal or the declaration that is true now.

        **The way back, not the whole list.**  The error is a feedback channel:
        naming the loaded set put up to a hundred names into a result the model
        carried for the rest of the conversation.  The two tools that answer the
        loaded case are always loaded (`REQUIRED_AUTOLOAD`), so the sentence can
        be one instruction rather than a list.

        A hub that cannot answer leaves the both-cases sentence: the call has
        already failed, and its explanation may not become a turn failure.
        """
        name = call.name
        detail = ""
        hint_error = ""
        if self._exists is not None:
            try:
                found = await self._exists(name)
            except Exception as exc:  # noqa: BLE001 - a hint, not the call
                logger.info("could not ask the catalogue about %r: %s", name, exc)
                # **The generic sentence may not stand in for a failed ask.**
                # The model knows the call failed; what it does not know is
                # whether the name is unknown or the hint could not be asked —
                # and those send it to different next steps.  The clause names
                # the failure rather than leaving the generic sentence to read
                # as a verdict.
                hint_error = str(exc)
                found = None
            if found == CATALOGUE_PRESENT:
                detail = (
                    f"tool {name!r} is in the catalogue but not in your "
                    f"list. Load it with func_tool_load, then call it."
                )
            elif found == CATALOGUE_STARTING:
                detail = (
                    f"tool {name!r} is not in the catalogue yet — the "
                    f"catalogue is still loading. Retry this call in a few "
                    f"seconds; if it is still missing, use tool_search to find "
                    f"a tool that does this."
                )
            elif found == CATALOGUE_MISSING:
                detail = (
                    f"no tool named {name!r} exists in the catalogue. "
                    f"Use tool_search to find a tool that does this, then load "
                    f"it with func_tool_load."
                )
        if not detail:
            detail = (
                f"unknown tool {name!r} — not in your tool list. "
                f"Find it with tool_search, then load it with func_tool_load."
            )
            if hint_error:
                detail += f" (The catalogue could not be asked about it: {hint_error})"
        if call.error is not None:
            return f"Error: {call.error}\n{detail}", False
        return f"Error: {detail}", False
