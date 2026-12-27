# ai-engineering-lab: agent notes

Small, tested LLM systems built in the open, with climate, materials and chemistry data.

- Org `nghiep-pham-ecosys`, area `lab`, public repo, default branch `main`.
- The workspace rules apply: read `../../CLAUDE.md` (the `ecosys` root) first. This file imports nothing.
- Sessions start at the workspace root. A session opened here still follows the root rules.
- Public repo: no personal data, no employer, client or recruiter names, no contact details, no claude.ai links
  (spec §10.2). Tests use synthetic data only (Example Co, Acme).

## Commands

| Command | Does |
|---|---|
| `just ci` | everything CI runs: unit tests, actionlint, gitleaks |
| `just test` | unit tests (`unittest`, files `tests/test_*.py`) |

## Ship

Commit `type: description` with a body line `Refs <repo>#<n>`; never `Fixes` or `Closes`.
PR checks: `ci-result` and `pr-title`. Merge only through `tools/ship/merge` in `ecosys` (skill `ship`).
