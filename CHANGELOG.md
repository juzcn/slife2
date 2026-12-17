# Changelog

All notable changes to slife2 are recorded here from 2026-12-17 onward.
Earlier history is in the git log and release tags.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- Context decision argument assembly moved into the agent-invisible helper
  tools `__context_rebuild_helper` and `__turn_compact_helper`. A helper's
  only failure is its own LLM call; that failure is written as the harness
  tool pair's result (`argument assembly failed: <reason>`), and the harness
  tool itself validates every argument it receives.

[Unreleased]: https://github.com/juzcn/slife2/compare/v0.6.0...HEAD
