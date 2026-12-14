# CLAUDE.md

Follow [AGENTS.md](AGENTS.md) for repository commands, architecture, coding
style, verification, release rules, and git conventions. It is the maintained
source of truth for agents working on Calc Flow.
The [Claude code-style rule](.claude/rules/code-style.md) mirrors the repository's
[`code-style` skill](.agents/skills/code-style/SKILL.md).

Published documentation lives under [docs/](docs/), starting with
[the introduction](docs/introduction.md). Keep current behavior in those docs
and historical changes in [CHANGELOG.md](CHANGELOG.md).

The specialist team is defined in [`.codex/agents/`](.codex/agents/README.md).
Use its workflow for implementation and independent review. Implementers can
synchronize small documentation changes. Route dedicated documentation work
to `cf-doc-writer` before final review. Synchronize team changes from the
canonical `.codex/agents/` definitions to their `.claude/agents/` mirrors.

The retained `.claude/api-notes/` and `.claude/specs/` files are byte-identical
compatibility mirrors of their `.codex/artifacts/` counterparts; new planning
artifacts belong under `.codex/artifacts/`.
