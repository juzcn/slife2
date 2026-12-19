# Changelog

All notable changes to slife2 are recorded here from 2026-12-17 onward.
Earlier history is in the git log and release tags.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- TUI display modes `classic` and `live` (`tui.display:`), toggled with `Ctrl+L`
  and shown in the status bar. Live mode redraws the history after a context
  rebuild and hides messages a turn compaction hides; switching back to classic
  restores the classic transcript. The toggle writes the choice back to the
  config so the next start restores it.
- The `eps-data` remote MCP server (`https://mcp.sozdata.com/mcp`, Streamable
  HTTP, Bearer auth via `SOZDATA_API_KEY`).

### Changed

- Context decision argument assembly moved into the agent-invisible helper
  tools `__context_rebuild_helper` and `__turn_compact_helper`. A helper's
  only failure is its own LLM call; that failure is written as the harness
  tool pair's result (`argument assembly failed: <reason>`), and the harness
  tool itself validates every argument it receives.
- The bundled `arxiv` MCP server installs its package from the Tsinghua PyPI
  mirror (`UV_DEFAULT_INDEX`).

### Removed

- The installer scripts `scripts/install.sh`, `scripts/install.ps1`,
  `scripts/install.cmd` and `scripts/install_helper.py`.

### Fixed

- MCP tool results include `structuredContent` as JSON in the text unless the
  text blocks already carry it, so a server that points at the structured form
  in its text and keeps the answer only there no longer hides the data.

[Unreleased]: https://github.com/juzcn/slife2/compare/v0.6.0...HEAD
