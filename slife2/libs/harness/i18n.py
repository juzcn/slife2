"""The interface's two languages: English and Chinese, chosen from the OS.

One translation table and a :func:`t` accessor.  Two languages only, no YAML, no
catalogs, no dependency — detection is the OS's own answer in a dozen lines of
stdlib, and the whole user-facing surface is the strings in this one file.

**It lives in the libraries because the lines cross process boundaries.**  The
window draws most of these, and two of them — a peer or a channel coming online —
are composed by a *daemon* that must not import the terminal package for the
vocabulary (`slife2.libs.harness.notes`).  One table, imported by both sides,
is what keeps `⚡ jill online` from being spelled twice.

**What is translated is the interface, and nothing else.**  The model never reads
any of this: the system prompt, every tool schema, every job's result strings and
every log line are English by rule, and a conversation that changed language with
the terminal's would be a second variable in the one place a difference is
expensive to find.  External text — a tool's result, a peer's message, a
daemon's own sentence — passes through untouched, because it is somebody else's
words rather than this window's chrome.  Tool *labels* stay English too: `read
file` is a name the model calls, and translating it would put the screen and the
tool list in disagreement about what a tool is called.

**A missing key raises rather than rendering blank.**  `t()` is looked up in a
plain dict and `str.format` is always applied, so a typo'd key and a forgotten
placeholder are both a `KeyError` at the call site — which is where the bug is —
instead of an empty slot or a literal `{err}` on somebody's screen.  Strings
without placeholders format to themselves.

**The language is decided once, before anything is built.**  It is resolved at
import from the OS and `--lang` (`slife2.main`) overrides it at start-up, so
every `t()` in this process answers the same way and a string composed early —
the prompt's placeholder, the status bar's first connection state — cannot
disagree with one composed late.  Nothing switches it while a window is up.
Tests override it through :func:`set_language`; the autouse fixture in
`tests/conftest.py` pins it to English, so the suite's assertions do not depend
on the locale of the machine running them.
"""

from __future__ import annotations

import locale
import os
import sys


def _on_windows() -> bool:
    """Whether this is the one platform whose UI language is not in the C locale.

    A function rather than the comparison inlined below, because a type checker
    folds `sys.platform == "win32"` against the machine it is *analysing* on and
    then calls the other branch unreachable — which is true of the analysis and
    false of the code.  Here the answer is a `bool` that nothing can fold.
    """
    return sys.platform == "win32"


def _os_language() -> str:
    """The OS display language tag — ``zh_CN``, ``en_US``, ...

    **Windows keeps the UI language out of the C locale**, so the Win32 API is
    asked directly: an English Windows in Spain reports ``es_ES`` from
    `locale.getlocale()`, which is the *region* rather than the language the
    interface is in.  `GetUserDefaultUILanguage` is the user's own setting,
    falling back to the system's when none is set — which is the language the
    window should follow.  Elsewhere the POSIX variables are the authority, most
    specific first (`LC_ALL` overrides `LANG`, as POSIX specifies).
    """
    if _on_windows():  # pragma: no cover — Windows-only
        import ctypes

        # `windll` is a Windows-only attribute of `ctypes`, so a checker
        # analysing another platform cannot see it at all — the same ignore the
        # kernel32 calls carry (`slife2.libs.host.runtime`), for the same reason:
        # the attribute is real on the one platform this branch runs on.
        langid = ctypes.windll.kernel32.GetUserDefaultUILanguage()  # type: ignore[attr-defined]
        return locale.windows_locale.get(langid, "")
    return (
        os.environ.get("LC_ALL")
        or os.environ.get("LC_MESSAGES")
        or os.environ.get("LANG")
        or ""
    )


def _detect_language() -> str:
    """``"zh"`` for any Chinese locale, else ``"en"``.

    A tag like ``zh`` / ``zh_CN`` / ``zh_HK`` counts as Chinese on its ``zh``
    prefix: Simplified, Traditional and the region variants share the strings
    here, and a window that refused one of them would be a window with no words
    in it.  Detection never raises — the OS query can fail on an unknown
    language id or an unset environment — and any failure degrades to English,
    because a window that cannot be drawn is worse than one in the wrong
    language.  **That degrade is the fallback registered in SDD Appendix C**:
    *it gives up* the operator's locale, *it does not cover* a locale that
    resolves, and the failure goes nowhere because the window it draws is the
    only thing the answer feeds.
    """
    try:
        code = _os_language().lower()
    except Exception:  # noqa: BLE001 - degrade to English on any detection failure
        return "en"
    return "zh" if code.startswith("zh") else "en"


#: Resolved once at import, overridable before anything is built (`set_language`).
_LANGUAGE: str = _detect_language()


def set_language(lang: str) -> None:
    """Override the active language — `--lang`, and the tests' own pin."""
    global _LANGUAGE
    _LANGUAGE = lang


#: key → {lang: text}.  Every user-facing string of the window lives here.
#:
#: **The glyphs are not in these strings.**  `slife2.libs.harness.glyphs.GLYPHS`' marks
#: (▸ ▾ ⟐ ↑ ✗ ✓ …) are attached as their own spans at the call site, so a
#: translation cannot drop one, and no entry carries a symbol that is not a word.
#: The one thing that *is* inside the text is a trailing or leading space where
#: the string is a fragment of a line rather than a line — `" requests
#: approval"`, `"Switched to "` — because a translator moving the fragment has
#: to be able to move its spacing with it.
#:
#: **A counted noun is two keys rather than one.**  `str.format` has no plural
#: machinery and neither does this table, so `{n} turn` and `{n} turns` are
#: separate entries that Chinese gives the same value: the *caller* picks, which
#: is the only place that knows the count, and a language that inflects
#: differently from English is a value change rather than a code change.
_STRINGS: dict[str, dict[str, str]] = {
    # ── the harness's own lines (`slife2.libs.harness.notes`) ──────────────────────
    # The count of turns, in the two spellings the notes below are written in.
    "turn_one": {
        "en": "{n} turn",
        "zh": "{n} 轮",
    },
    "turn_many": {
        "en": "{n} turns",
        "zh": "{n} 轮",
    },
    # History came back when the window opened.
    "restored": {
        "en": "restored {turns}",
        "zh": "已恢复 {turns}",
    },
    # What one turn's context decision chose to run on.  Two counts that are not
    # the same number: what it kept of the conversation in hand, and how many
    # earlier turns it went to the log for.
    # The trim's five lists, as the one sentence the transcript shows.  The
    # verdict a name carries is its list's, so each label is that verdict.
    "trim_unloaded": {
        "en": "unloaded: {names}",
        "zh": "已卸载：{names}",
    },
    "trim_refused": {
        "en": "refused (the system needs them): {names}",
        "zh": "拒绝（系统需要）：{names}",
    },
    "trim_no_load_state": {
        "en": "no load state: {names}",
        "zh": "无加载状态：{names}",
    },
    "trim_unknown": {
        "en": "unknown: {names}",
        "zh": "未知：{names}",
    },
    "trim_not_loaded": {
        "en": "not loaded: {names}",
        "zh": "未加载：{names}",
    },
    "trim_nothing": {
        "en": "nothing to unload",
        "zh": "没有可卸载的",
    },
    # A recall that could not use its cross-encoder.  The status is the context
    # server's (`"unavailable"`, `"failed"`, `"empty"`); the sentence is the
    # window's, and it says what the person actually lost — the fused order
    # stands in place of the ranker's.
    # A turn the person stopped.
    "interrupted": {
        "en": "interrupted",
        "zh": "已中断",
    },
    # A turn that stopped itself — the harness's record, with its own reason
    # quoted rather than restated.
    "turn_failed": {
        "en": "turn failed: {error}",
        "zh": "轮次失败：{error}",
    },
    # A turn that was cut short before its answer — cancelled by its caller or
    # stopped by the harness — with the reason quoted for the same reason.
    "turn_interrupted": {
        "en": "turn interrupted: {reason}",
        "zh": "轮次中断：{reason}",
    },
    # The window could not put its agent on the mesh, and why.  `reason` is the
    # transport's own sentence, quoted rather than restated.
    "not_on_the_mesh": {
        "en": "not on the mesh: {reason}",
        "zh": "不在 A2A 网上：{reason}",
    },
    # A peer, or a channel's own link, coming up and going away.  One sentence
    # for both, because to the person reading a transcript they are the same
    # news; what the two producers supply is the name.
    "online": {
        "en": "{name} online",
        "zh": "{name} 在线",
    },
    "offline": {
        "en": "{name} offline",
        "zh": "{name} 离线",
    },
    # A peer taking or leaving a role.  The post is a name, not an agent, and
    # the line is how another agent learns whom to name in `_approve`.
    "post_taken": {
        "en": "{name} takes the post {post}",
        "zh": "{name} 上岗 {post}",
    },
    "post_left": {
        "en": "{name} leaves its post",
        "zh": "{name} 下班",
    },
    # A fallback fired and the person should know: `effect` is what they can no
    # longer count on, `reason` is the cause and the repair.  Once per
    # condition (`slife2.libs.harness.degrade`), never per poll.
    "degraded": {
        "en": "! {effect} — {reason}",
        "zh": "！{effect} — {reason}",
    },
    # ── a restored conversation (`slife2.tui.restore`) ────────────────────
    # One stored row the screen could not read.  The row itself goes to the log;
    # this is what the person is told, because the note under it counts what did
    # come back.
    "turn_unreadable": {
        "en": "a stored turn could not be drawn",
        "zh": "有一条存档轮次无法绘制",
    },
    # ── the window (`slife2.tui.app`) ─────────────────────────────────────
    # The prompt, addressed to whoever this instance is.
    "input_placeholder": {
        "en": "Message {agent}…",
        "zh": "给 {agent} 发消息…",
    },
    # The status bar's connection word.  Two states on screen and no more; the
    # reasons are `system_health`'s (`SDD.md` §10.2).
    "connection_connecting": {
        "en": "connecting",
        "zh": "连接中",
    },
    "connection_disconnected": {
        "en": "disconnected: {err}",
        "zh": "连接已断开：{err}",
    },
    # What a turn, a switch or an approval raises when there is no transport.
    "not_connected": {
        "en": "not connected to the agent server ({state})",
        "zh": "未连接到 agent server（{state}）",
    },
    # `Ctrl+S` with nothing to offer: said rather than shown as an empty picker,
    # because a list with no rows is a key that looks broken.  The tool that
    # would fix it is the thing worth naming.
    "no_models": {
        "en": "no models are configured; `model_set` adds one",
        "zh": "未配置任何模型；可用 `model_set` 添加",
    },
    "model_list_failed": {
        "en": "the models could not be listed: {err}",
        "zh": "无法列出模型：{err}",
    },
    "model_switch_failed": {
        "en": "the model was not switched: {err}",
        "zh": "模型未切换：{err}",
    },
    # The switch that happened.  **Two keys and not one**, because the second
    # clause is conditional and a template that always carried it would have to
    # translate an empty string: `moved` is empty when nothing was running, and
    # the app passes the clause in (`slife2.tui.app.action_switch_model`).  The
    # wording is the window's, and the facts in it are the agent server's.
    "model_switched": {
        "en": "`default:` is now `{default}`; it was `{previous}`.{moved}",
        "zh": "`default:` 现在是 `{default}`；之前是 `{previous}`。{moved}",
    },
    "model_switched_moved": {
        "en": " {n} conversation(s) already running moved with it, from the next turn.",
        "zh": " {n} 个已经在跑的对话也随之切换，从下一轮开始。",
    },
    # The approval answer that arrived after the turn it belonged to had ended.
    "approval_undelivered": {
        "en": "the answer was not delivered: {err}",
        "zh": "答复未能送达：{err}",
    },
    # ── a tool call's panel (`slife2.tui.widgets`) ────────────────────────
    # The four states of a call, as the collapsed header row's trailing word.
    # The fourth is not a failure: it says the turn ended while the window was
    # still waiting, which is a fact about the turn and not about the tool —
    # so it is drawn in the dim colour, with no verdict attached.
    "tool_running": {
        "en": "running",
        "zh": "运行中",
    },
    "tool_done": {
        "en": "done",
        "zh": "完成",
    },
    "tool_error": {
        "en": "error",
        "zh": "错误",
    },
    "tool_interrupted": {
        "en": "interrupted",
        "zh": "已中断",
    },
    # The line under it, in the expanded panel.  It says the one thing the window
    # knows — the turn ended first — and deliberately does not distinguish a
    # cancellation from a failure: the difference is the turn's business and is
    # already on screen above it, and what a reader of *this* panel needs is why
    # there is no result under it.
    "tool_interrupted_note": {
        "en": "The turn ended before this call answered, so there is no result to show.",
        "zh": "本轮在此调用返回前就已结束，因此没有结果可显示。",
    },
    "tool_arguments": {
        "en": "Arguments",
        "zh": "参数",
    },
    "tool_no_arguments": {
        "en": "(no arguments)",
        "zh": "（无参数）",
    },
    "tool_error_heading": {
        "en": "Error",
        "zh": "错误",
    },
    "tool_result_heading": {
        "en": "Result",
        "zh": "结果",
    },
    # What the tool returned, when that is more than the preview shows.  The
    # number is the whole result's, which is the one fact the preview cannot
    # carry.
    "tool_result_chars": {
        "en": "{n:,} characters in all",
        "zh": "共 {n:,} 字符",
    },
    # ── reasoning (`slife2.tui.widgets.AssistantMessage`) ─────────────────
    # The label, and the count the collapsed form carries beside it.  Chinese
    # counts reasoning in characters too, so `字` rather than `字符`: the block
    # is prose, and that is the counter a reader of it expects.
    "thinking": {
        "en": "Thinking",
        "zh": "思考",
    },
    "thinking_chars": {
        "en": "({n:,} chars)",
        "zh": "（{n:,} 字）",
    },
    # ── token counts ──────────────────────────────────────────────────────
    # Under an answer, and in the status bar when the model has no window to be
    # a percentage of.  One key for both, because it is one word — and it is a
    # key at all rather than a literal because it is written twice.
    #
    # **The two values are the same on purpose.**  `token` is the word Chinese
    # technical writing uses; the entry exists so that a translator looking for
    # it finds it, not because this file has a better one.
    "tokens": {
        "en": "{n:,} tokens",
        "zh": "{n:,} tokens",
    },
    # ── the model picker (`slife2.tui.widgets.ModelPicker`) ───────────────
    "picker_title": {
        "en": "Switch model",
        "zh": "切换模型",
    },
    # A conversation on a model this list does not offer.  Said, so the missing
    # cursor is not read as a broken picker and `Enter` doing nothing is
    # explained rather than felt.
    "picker_missing": {
        "en": "{name} is not one of these — Enter picks nothing",
        "zh": "{name} 不在其中 — Enter 不会选择任何模型",
    },
    # …and what to call that model when the record has no name at all.
    "picker_model_in_use": {
        "en": "the model in use",
        "zh": "当前使用的模型",
    },
    # The hint row.  The *keys* are the keys and stay as they are; only the
    # action words after them are words.
    "picker_select": {
        "en": "select",
        "zh": "选择",
    },
    "picker_pick": {
        "en": "pick",
        "zh": "确认",
    },
    "picker_cancel": {
        "en": "cancel",
        "zh": "取消",
    },
    # ── the surface panel (`slife2.tui.surface.panel`) ───────────────────
    # The panel's footer, drawn in its border subtitle.  The key names stay as
    # they are; only the actions after them are words.
    "surface_hint": {
        "en": "Esc cancels  ·  Tab moves focus",
        "zh": "Esc 取消  ·  Tab 切换焦点",
    },
    # A surface the model gave no title for is still named by the interface,
    # with the kind the registry dispatched on.  `a2ui` is a proper name and
    # stays as it is; `{kind}` is the envelope's, not this table's.
    "surface_untitled": {
        "en": "{kind} surface",
        "zh": "{kind} 界面",
    },
    # The label a Button falls back to when the model's label component is
    # empty.  The catalog requires a label child; this is what a broken one
    # reads as rather than a blank button.
    "surface_submit": {
        "en": "Submit",
        "zh": "提交",
    },
    # ── the conversation picker (`slife2.tui.widgets.ConversationPicker`) ─
    "conversation_picker_title": {
        "en": "Watch a subagent or agent task",
        "zh": "观看 subagent 或 agent task",
    },
    # The two kinds of row.  A subagent and a task may share a name, so the
    # kind is what says which server the row belongs to.
    "picker_kind_subagent": {
        "en": "subagent",
        "zh": "subagent",
    },
    "picker_kind_task": {
        "en": "task",
        "zh": "task",
    },
    # `Ctrl+O` with nothing to offer.  Said rather than shown as an empty
    # picker, for `no_models`'s reason: a list with no rows is a key that looks
    # broken, and the tools that would fix it are the things worth naming.
    "nothing_to_watch": {
        "en": (
            "{agent} has nothing to watch yet; the model makes a subagent with "
            "`subagent_create` or starts a task with `agent_task_start`"
        ),
        "zh": (
            "{agent} 还没有可观看的 subagent 或 agent task；模型可用 "
            "`subagent_create` 创建，或用 `agent_task_start` 启动"
        ),
    },
    "subagents_failed": {
        "en": "the subagents could not be listed: {err}",
        "zh": "无法列出 subagent：{err}",
    },
    "tasks_failed": {
        "en": "the agent tasks could not be listed: {err}",
        "zh": "无法列出 agent task：{err}",
    },
    # ── the watch screen (`slife2.tui.watch`) ─────────────────────────────
    "watch_header": {
        "en": "watching {subagent} — Esc closes",
        "zh": "正在观看 {subagent} — Esc 关闭",
    },
    "watch_task_header": {
        "en": "watching task {task} — Esc closes",
        "zh": "正在观看 task {task} — Esc 关闭",
    },
    # The task's brief, above the live turn.  The status is the server's word
    # (`running`, `finished`, ...), drawn as it was written rather than mapped.
    "task_brief_title": {
        "en": "task {name} — {status}",
        "zh": "task {name} — {status}",
    },
    "watch_failed": {
        "en": "the conversation could not be watched: {err}",
        "zh": "无法观看该对话：{err}",
    },
    # The protocol's first frame is the history; one that is not is a build
    # this screen cannot read, said rather than drawn as if the live half were
    # the whole conversation.
    "watch_snapshot_missing": {
        "en": "the watch stream did not open with the conversation's history",
        "zh": "观看流没有以会话历史开头",
    },
    "watch_closed": {
        "en": "watching ended: {reason}",
        "zh": "观看结束：{reason}",
    },
    "watch_closed_generic": {
        "en": "watching ended",
        "zh": "观看结束",
    },
    # ── the approval row (`slife2.tui.widgets.ApprovalPrompt`) ────────────
    # Leading spaces, because the tool's name is a span of its own before it:
    # the fragment carries its own separator, so a translation that reorders the
    # sentence does not have to reach back into the code for one.
    "approval_requests": {
        "en": "  requests approval",
        "zh": "  请求批准",
    },
    "approval_more": {
        "en": "{n} more",
        "zh": "还有 {n} 项",
    },
    "approval_approve": {
        "en": "approve",
        "zh": "批准",
    },
    "approval_deny": {
        "en": "deny",
        "zh": "拒绝",
    },
    "approval_approved": {
        "en": "approved",
        "zh": "已批准",
    },
    "approval_denied": {
        "en": "denied",
        "zh": "已拒绝",
    },
    "approval_delegated": {
        "en": "waiting for {post} to approve {name}",
        "zh": "等待 {post} 审批 {name}",
    },
    "signature_queued": {
        "en": "another signature is waiting; answer this one first",
        "zh": "还有一项签名在等待；请先回答当前这一项",
    },
    # ── what a model *is* (the picker's note, and the status bar) ─────────
    "model_context": {
        "en": "ctx {n:,}",
        "zh": "上下文 {n:,}",
    },
    "model_thinking": {
        "en": "thinking",
        "zh": "推理",
    },
    "model_vision": {
        "en": "vision",
        "zh": "视觉",
    },
    # ── the plan strip (`slife2.tui.widgets.PlanView`) ────────────────────
    # How much of the model's own list it says is done.  The statuses themselves
    # are glyphs, and the item text is the model's, so this is the only word the
    # strip adds.
    "plan_header": {
        "en": "plan {done}/{total}",
        "zh": "计划 {done}/{total}",
    },
    # ── the status bar (`slife2.tui.widgets.StatusBar`) ───────────────────
    # The display mode the window is in: the classic transcript, or Live mode
    # following the model's live view (`tui.display:`).
    "status_mode_classic": {
        "en": "classic mode",
        "zh": "经典模式",
    },
    "status_mode_live": {
        "en": "Live mode",
        "zh": "Live 模式",
    },
    "display_mode_unsaved": {
        "en": "the display mode was not saved: {err}",
        "zh": "显示模式未写入配置：{err}",
    },
    "status_working": {
        "en": "working",
        "zh": "处理中",
    },
    # Messages sent that have not had their turn yet.
    "status_queued": {
        "en": "{n} queued",
        "zh": "{n} 个排队中",
    },
    # The model's list against the catalogue: loaded first, every category
    # after — so a skill and a CLI entry count in the total.  The label leads in
    # both languages, which also keeps the numbers where the eye expects them
    # beside the other counts.
    "status_tools_loaded": {
        "en": "tools {loaded}/{total}",
        "zh": "工具 {loaded}/{total}",
    },
    # The tool servers behind the tools: how many answered, out of how many are
    # supposed to.  The denominator leaves out switched-off entries — the bar
    # reports health, and a server somebody switched off is configuration.
    "status_servers": {
        "en": "servers {ready}/{total}",
        "zh": "服务器 {ready}/{total}",
    },
    # The one dim row's key hint.  **The key caps stay English** — `Esc`, `Ctrl+S`
    # — because they are what is printed on the keyboard and a translated one
    # breaks the key-to-action scan; the words after them are the words.
    "status_keybinds": {
        "en": "Esc/Ctrl+C interrupt  Ctrl+S model  Ctrl+O watch  Ctrl+L mode  Ctrl+C quit",
        "zh": "Esc/Ctrl+C 中断  Ctrl+S 模型  Ctrl+O 观看  Ctrl+L 模式  Ctrl+C 退出",
    },
}


def t(key: str, **fmt: object) -> str:
    """The localized string for *key*, formatted with *fmt*.

    Looked up strictly and formatted unconditionally, so both a key that does
    not exist and a placeholder nobody supplied raise `KeyError` here — at the
    call site, which is where the typo is — rather than reaching a screen as a
    blank slot or a literal `{err}`.  A key with no placeholders formats to
    itself, so there is one code path rather than two.
    """
    entry = _STRINGS[key]
    text = entry.get(_LANGUAGE, entry["en"])
    return text.format(**fmt)
