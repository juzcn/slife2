"""The guide is the system's, and only the system prompt reads it.

`AGENTS.md` — the model's guide to its own tools — is a system-delivered file
installed beside the configuration, not a template shipped inside the package.
These tests hold that boundary: the system prompt carries the home's text, a
prompt of one's own can place it, an instruction template reads nothing from the
home, and a home without the guide is refused by name rather than rendered with
a blank section.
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
from slife2.libs.turn.prompt import (
    opening_messages,
    render_instruction,
    render_system_prompt,
)

pytestmark = pytest.mark.unit


def test_the_system_prompt_carries_the_homes_agents_md(isolated_runtime: Path) -> None:
    """The shipped prompt opens with the home document, read from the home.

    `isolated_runtime` writes a stub guide; replacing it here is the whole
    assertion that the text in the prompt is *this home's* file rather than
    anything packaged with the build.
    """
    (isolated_runtime / "AGENTS.md").write_text("THE HOME'S GUIDE\n", encoding="utf-8")

    prompt = render_system_prompt(None, agent_name="jack")

    assert "THE HOME'S GUIDE" in prompt
    assert prompt.count("THE HOME'S GUIDE") == 1


def test_a_prompt_of_ones_own_can_place_the_guide(
    tmp_path: Path, isolated_runtime: Path
) -> None:
    """`agents_md` is in the context, so a config-named prompt decides where."""
    (isolated_runtime / "AGENTS.md").write_text("GUIDE\n", encoding="utf-8")
    template = tmp_path / "mine.j2"
    template.write_text("before\n{{ agents_md }}after", encoding="utf-8")

    assert render_system_prompt(template) == "before\nGUIDE\nafter"


def test_a_home_without_its_guide_is_refused_by_name(
    isolated_runtime: Path,
) -> None:
    """A missing guide is an error, not a prompt with a blank section.

    The guide is required as the configuration is: a home without one is named
    where the prompt is rendered, and the sentence says where the file goes.
    """
    (isolated_runtime / "AGENTS.md").unlink()

    with pytest.raises(ConfigError, match="AGENTS.md") as failed:
        render_system_prompt(None, agent_name="jack")

    assert str(isolated_runtime) in str(failed.value)


def test_a_guide_that_cannot_be_read_is_not_a_missing_one(
    isolated_runtime: Path,
) -> None:
    """**A failure is not a verdict** (SDD Appendix C): a directory sitting
    where the guide should be is named as unreadable, not as a home without
    one — the two send a person to different fixes."""
    guide = isolated_runtime / "AGENTS.md"
    guide.unlink()
    guide.mkdir()

    with pytest.raises(ConfigError, match="cannot read"):
        render_system_prompt(None, agent_name="jack")


def test_an_instruction_template_reads_nothing_from_the_home(
    tmp_path: Path, isolated_runtime: Path
) -> None:
    """`render_instruction` is one turn's text, and a turn is the same in every home.

    The home's guide is deleted before the render to prove the instruction path
    never looked for it: the decision template and its siblings must not acquire a home
    dependency the system prompt alone is supposed to have.
    """
    (isolated_runtime / "AGENTS.md").unlink()
    template = tmp_path / "instruction.j2"
    template.write_text("one turn's text", encoding="utf-8")

    assert render_instruction(template) == "one turn's text"


def test_an_instruction_template_that_asks_for_the_guide_is_refused(
    tmp_path: Path,
) -> None:
    """The two entry points are not interchangeable.

    A template rendered through `render_instruction` that asks for `agents_md` is
    a system prompt rendered the wrong way; an empty string would drop the
    section it asked for without a word, so the value raises instead.
    """
    template = tmp_path / "instruction.j2"
    template.write_text("{{ agents_md }}", encoding="utf-8")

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

    prompt = render_system_prompt(None, agent_name="jack", post=post)

    assert "the finance post" in prompt
    assert 'Your principal is "ceo"' in prompt
    assert "expense=machine" in prompt
    assert "default=human" in prompt


def test_without_a_post_the_prompt_has_no_charter(isolated_runtime: Path) -> None:
    """The classic profile's prompt is the one every existing agent reads."""
    prompt = render_system_prompt(None, agent_name="jack")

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
