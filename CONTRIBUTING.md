# Contributing

Thanks for considering a contribution. This is a small demo project,
but well-scoped fixes and additions are welcome.

## Development setup

See the README quick-start sections. TL;DR:

```bash
# backend
uv venv .venv --python 3.11
.venv/Scripts/activate          # Windows
# source .venv/bin/activate     # macOS / Linux
cd backend && uv pip install -e ".[dev]" && cd ..
cp .env.example .env            # fill in real LLM keys
DM_DEFENSE_EMBED_STUB=1 python scripts/build_rag_index.py

# frontend
cd frontend && pnpm install
```

## Before opening a PR

All of these must pass locally:

```bash
DM_DEFENSE_EMBED_STUB=1 pytest backend/tests -q
ruff check backend scripts
mypy backend --ignore-missing-imports
cd frontend && pnpm exec tsc --noEmit && pnpm build
```

Plus:

1. Add or update tests for any behaviour change.
2. Keep commits focused; squash WIP commits before pushing.
3. Update `CHANGELOG.md` under an `[Unreleased]` section.

## In scope

- Bug fixes
- New scenario cards or fingerprints (with public-source attribution)
- New eval ablations or metrics
- Documentation improvements
- Frontend a11y / i18n improvements

## Out of scope

Anything that would generate, optimize, or operationalize abusive
messaging tactics. This project is defensive only — do not submit
content that could be repurposed offensively.

## Reporting bugs

Open a GitHub issue with:

- Expected behaviour
- Actual behaviour (logs, stack trace, screenshots)
- Repro steps and environment (`python --version`, `node --version`,
  OS, whether `DM_DEFENSE_EMBED_STUB=1` was set)

## Reporting security issues

See [SECURITY.md](SECURITY.md) if present, otherwise open a private
GitHub Security Advisory rather than a public issue.
