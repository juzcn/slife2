"""The guide is a shipped template rendered for the selected policy.

`guide.j2` — the model's guide to its own tools — lives in the packaged
templates, not in the home: its harness-tool list follows the selected
`messages.live_context` policy's `model_visible_tools()` over the fixed
`_check_new_input`.  These tests hold that boundary: the system prompt carries
the rendered guide, an instruction template has no guide to ask for, and the
guide names only the harness tools the conversation actually has.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from slife2.libs.host.config import (
    ConfigError,
    OrganizationSettings,
    PostSettings,
    ProfileSettings,
    default_config,
)
from slife2.libs.host.subagents import SubagentSpec
from slife2.libs.live_context.kinds.message_granularity import MESSAGE_GRANULARITY
from slife2.libs.turn.prompt import (
    opening_messages,
    render_guide,
    render_instruction,
    render_system_prompt,
)

pytestmark = pytest.mark.unit

#: A stable line of `guide.j2`, used to place the guide in a stacked prompt.
GUIDE_LINE = "Tool schemas are in the catalogue."


def _with_messages(config, policy):
    """*config* selecting *policy* on the `messages.live_context` surface."""
    surface = config.context_config.surfaces["messages.live_context"]
    context = replace(
        config.context_config,
        surfaces={
            **config.context_config.surfaces,
            "messages.live_context": replace(
                surface,
                selected=policy.name,
                policies={**surface.policies, policy.name: policy},
            ),
        },
    )
    return replace(config, context_config=context)


def test_the_system_prompt_carries_the_guide_rendered_for_the_policy(
    isolated_runtime: Path,
) -> None:
    """The shipped prompt carries the guide, rendered from `guide.j2`."""
    prompt = render_system_prompt(None, live=default_config(), agent_name="jack")

    assert GUIDE_LINE in prompt
    assert prompt.count(GUIDE_LINE) == 1
    for tool in (
        "_check_new_input",
        "_context_rebuild",
        "_context_compact",
    ):
        assert tool in prompt, tool


def test_the_guide_lists_only_the_selected_policies_harness_tools() -> None:
    """**The harness-tool paragraph follows the selected policy.**

    `dual_granularity` names `_context_rebuild` / `_context_compact`;
    `message_granularity` names `_context_select` / `_context_trim`; both
    include the fixed `_check_new_input`.
    """
    dual = render_guide(default_config())
    assert "_check_new_input" in dual
    assert "_context_rebuild" in dual and "_context_compact" in dual
    assert "_context_select" not in dual and "_context_trim" not in dual

    granular = render_guide(_with_messages(default_config(), MESSAGE_GRANULARITY))
    assert "_check_new_input" in granular
    assert "_context_select" in granular and "_context_trim" in granular
    assert "_context_rebuild" not in granular and "_context_compact" not in granular


def test_an_instruction_template_needs_no_home(tmp_path: Path) -> None:
    """`render_instruction` is one turn's text and touches no home document."""
    template = tmp_path / "instruction.j2"
    template.write_text("one turn's text", encoding="utf-8")

    assert render_instruction(template) == "one turn's text"


def test_an_instruction_template_that_asks_for_the_guide_is_refused(
    tmp_path: Path,
) -> None:
    """The two entry points are not interchangeable.

    A template rendered through `render_instruction` that asks for `guide` is
    a system prompt rendered the wrong way; an empty string would drop the
    section it asked for without a word, so the value raises instead.
    """
    template = tmp_path / "instruction.j2"
    template.write_text("{{ guide }}", encoding="utf-8")

    with pytest.raises(ConfigError, match="render_system_prompt"):
        render_instruction(template)


def test_a_post_charter_is_rendered_into_the_system_prompt(
    isolated_runtime: Path,
) -> None:
    post = PostSettings(
        description="the finance post",
        principal="ceo",
        approvals={"default": "human", "expense": "machine"},
    )

    prompt = render_system_prompt(
        None, live=default_config(), agent_name="jack", post=post
    )

    assert "the finance post" in prompt
    assert 'Your principal is "ceo"' in prompt
    assert "expense=machine" in prompt
    assert "default=human" in prompt


def test_without_a_post_the_prompt_has_no_charter(isolated_runtime: Path) -> None:
    """The classic profile's prompt is the one every existing agent reads."""
    prompt = render_system_prompt(None, live=default_config(), agent_name="jack")

    assert "Your principal" not in prompt
    assert "Approval rules" not in prompt


def _org_config(agent: str, description: str):
    """A home whose agent took the post `release` in profile `acme`."""
    from slife2.libs.host.runtime import AgentClaim, write_claim

    write_claim(AgentClaim.now(agent, post="release", post_profile="acme"))
    return replace(
        default_config(),
        organization=OrganizationSettings(
            profiles={
                "acme": ProfileSettings(
                    posts={"release": PostSettings(description=description)}
                )
            },
        ),
    )


def test_an_agents_opening_prompt_carries_its_post(isolated_runtime: Path) -> None:
    live = _org_config("jack", "the release post")

    messages = opening_messages("jack", "", live, SubagentSpec())

    assert messages
    assert "the release post" in messages[0].content


def test_the_prompt_carries_the_organizations_staffing(isolated_runtime: Path) -> None:
    """**The staffing snapshot is a prompt fact, not a tool call.**

    A leader has to know whether every post has somebody on duty before it can
    distribute work; the sentence names the holders and what is still waiting.
    """
    from slife2.libs.host import organization_doc

    live = _org_config("jack", "the release post")
    organization_doc.write_roster(
        "localhost",
        1883,
        "default",
        "default",
        "acme",
        {
            "release": {"agent": "jack", "status": "online"},
            "open": {"agent": "", "status": "unfilled"},
        },
    )

    messages = opening_messages("jack", "", live, SubagentSpec())

    assert messages
    prompt = messages[0].content
    assert "The organization's posts:" in prompt
    assert "jack (online)" in prompt
    assert "unfilled" in prompt
    assert "Waiting for: open" in prompt


def test_a_subagent_never_reads_a_post(isolated_runtime: Path) -> None:
    """**A subagent keeps today's prompt**, even when a post has its name.

    The post is a top-level agent's charter; a subagent's prompt is the shipped
    `subagent.j2`, and the name collision must not leak the charter into it.
    """
    live = _org_config("researcher", "A POST FOR THE SUBAGENT")

    messages = opening_messages(
        "jack", "researcher", live, SubagentSpec(role="research")
    )

    assert messages
    assert "A POST FOR THE SUBAGENT" not in messages[0].content
    assert "research" in messages[0].content


def test_the_agent_system_prompt_stacks_system_agent_and_the_guide(
    isolated_runtime: Path,
) -> None:
    live = default_config()

    messages = opening_messages("jack", "", live, SubagentSpec())
    system = str(messages[0].content or "")

    assert system.startswith("You are jack, a terminal agent. Be concise.")
    assert "▸ Subagent" not in system and "▸ Agent task" not in system
    assert system.index("You are jack,") < system.index(GUIDE_LINE)


def test_the_subagent_system_prompt_stacks_the_subagent_part_after_the_guide(
    isolated_runtime: Path,
) -> None:
    live = default_config()

    messages = opening_messages(
        "jack", "researcher", live, SubagentSpec(role="research")
    )

    assert messages
    system = str(messages[0].content or "")
    base = system.index("You are researcher, a terminal agent. Be concise.")
    guide = system.index(GUIDE_LINE)
    part = system.index("▸ Subagent")
    assert base < guide < part
    assert "one of jack's subagents — your role is research" in system
    assert "Nobody is watching this conversation" in system
    assert "subagent_task_response" in system


def test_an_agent_task_appends_the_task_part_to_the_makers_prompt(
    isolated_runtime: Path,
) -> None:
    live = default_config()

    agent_task = str(
        opening_messages("jack", "", live, SubagentSpec(), kind="agent_task")[0].content
    )
    assert "▸ Agent task" in agent_task and "▸ Subagent" not in agent_task
    assert agent_task.index(GUIDE_LINE) < agent_task.index("▸ Agent task")
    assert "do not use `_async`" in agent_task
    assert "answer with the result itself" in agent_task

    subagent_task = str(
        opening_messages(
            "jack",
            "researcher",
            live,
            SubagentSpec(role="research"),
            kind="agent_task",
        )[0].content
    )
    assert subagent_task.index(GUIDE_LINE) < subagent_task.index("▸ Subagent")
    assert subagent_task.index("▸ Subagent") < subagent_task.index("▸ Agent task")
    # Being last, the task part overrides the maker prompt's reply routing.
    assert (
        "Reply tools named above belong to the conversation you stand in"
        in subagent_task
    )


def test_a_headless_agents_task_keeps_the_agents_prompt_and_appends_the_task(
    isolated_runtime: Path,
) -> None:
    from slife2.libs.host.runtime import AgentClaim, write_claim

    write_claim(AgentClaim.now("jack", headless=True))
    live = default_config()

    system = str(
        opening_messages("jack", "", live, SubagentSpec(), kind="agent_task")[0].content
    )

    assert "Nobody is watching this conversation" in system
    assert system.rindex("Act on it") < system.rindex("▸ Agent task")


def test_the_task_user_message_carries_the_name_and_the_description() -> None:
    """`agent_task_user.j2` is the task's one input; the rules are the system
    prompt's `agent_task.j2` section."""
    opening = render_instruction(
        "agent_task_user.j2", name="research", description="DESC"
    )

    assert opening.startswith("▸ Agent task: research")
    assert "DESC" in opening
    for rule in ("do not use `_async`", "Nobody is waiting", "AgentTaskResult"):
        assert rule not in opening, rule
