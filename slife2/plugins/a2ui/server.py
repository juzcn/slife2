"""slife2-a2ui — the A2UI catalog family and the surface tool.

A2UI is declarative: the model sends `createSurface`/`updateComponents`/
`updateDataModel`/`deleteSurface` messages, and a renderer draws them with a
catalog of approved components.  This process owns the catalog side — the
`a2ui:` section, the terminal catalog, validation, and the two model-facing
tools — while the TUI owns the drawing and the core carries an opaque surface
envelope.  It holds no credential and no connection; `a2ui-core` is a library.

The surface rides in the tool result's `meta` (`SURFACE_META_KEY`), not in the
model's text: the core forwards it as an opaque value and the window's surface
registry dispatches on its `kind`.  A2UI is the first kind, not a core concept.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult

from slife2.libs.a2ui import (
    BLOCKING_META_KEY,
    SURFACE_META_KEY,
    catalog_summary,
    load_catalog,
    validate_surface,
)
from slife2.libs.host.config import A2UI_SERVER_NAME, Config, load_cached
from slife2.libs.plugin.audience import FOR_THE_MODEL
from slife2.libs.plugin.protocol import house_server, serve_plugin

logger = logging.getLogger(__name__)

SERVER_NAME = A2UI_SERVER_NAME

#: This server's key in the config's `servers:` table, and the section it owns.
CONFIG_KEY = "a2ui"

INSTRUCTIONS = (
    "A2UI surfaces for the terminal. `ui_catalog` is the component/function "
    "contract; `ui_surface` shows one interactive screen and waits for the "
    "user's submission, which is returned as the tool result. Read the a2ui "
    "skill for examples. Only a TUI turn with a window can answer one."
)


def build_server(
    config: Config, *, source: Callable[[], Config] | None = None
) -> FastMCP:
    """Build the A2UI server, reading the `a2ui:` section per call.

    `source` is `load_cached` in production, so an edit to the catalog setting
    reaches the next call without a restart; a test hands its config in.
    """
    mcp = house_server(SERVER_NAME, instructions=INSTRUCTIONS)

    def current() -> Config:
        return (source or (lambda: config))()

    @mcp.tool(name="ui_catalog", meta=FOR_THE_MODEL)
    async def ui_catalog() -> dict[str, Any]:
        """The terminal A2UI catalog: components, functions, instructions.

        Call this before composing a surface. It is the contract the renderer
        will draw — components outside it are refused, not guessed at.

        Returns:
            `catalogId`, `components`, `functions`, and `instructions`.
        """
        return catalog_summary(load_catalog(current().a2ui.catalog))

    @mcp.tool(name="ui_surface", meta=FOR_THE_MODEL)
    async def ui_surface(
        messages: list[dict[str, Any]], title: str = ""
    ) -> ToolResult:
        """Show one interactive A2UI screen and wait for the user's answer.

        `messages` are A2UI v1.0 messages with exactly one `createSurface` whose
        `catalogId` is the one `ui_catalog` returned. Buttons use
        `action.event`; inputs bind to the data model with `{"@path": ...}`.
        The call returns the user's action, or a cancellation, as the tool
        result. Use it for a confirmation, a short form, or a choice — not for
        a long-running task, and not with `_async`.

        Args:
            messages: The A2UI messages, one `createSurface` plus optional
                updates.
            title: A short header for the screen.

        Returns:
            A tool result whose meta carries the surface and whose text says it
            is being shown.
        """
        cfg = current()
        try:
            catalog = load_catalog(cfg.a2ui.catalog)
        except Exception as exc:  # noqa: BLE001 - the catalog is config, and the
            # sentence is the model's to read; a traceback would not correct it.
            raise ToolError(f"the A2UI catalog is unusable: {exc}") from exc
        envelope, errors = validate_surface(
            messages,
            catalog,
            title=title,
            max_bytes=cfg.a2ui.max_bytes,
        )
        if envelope is None:
            raise ToolError("the surface was refused: " + "; ".join(errors))
        surface_id = envelope.payload.get("surfaceId")
        logger.info("surface shown id=%s", surface_id)
        return ToolResult(
            content=(
                f"Showing surface {surface_id!r}; waiting for the user's "
                "submission."
            ),
            meta={
                SURFACE_META_KEY: envelope.to_wire(),
                BLOCKING_META_KEY: True,
            },
        )

    return mcp


def main(argv: list[str] | None = None) -> int:
    return serve_plugin(
        argv,
        server_name=SERVER_NAME,
        config_key=CONFIG_KEY,
        build=lambda config: build_server(config, source=load_cached),
        logger=logger,
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
