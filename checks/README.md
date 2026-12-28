# checks

Repo checks that CI runs. Python stdlib plus PyYAML, each with `unittest` tests.

| Check | What it reads |
|---|---|
| `check_manifest.py` | `data/manifest.yaml` and the files in git: required fields, a row and an open licence for each committed data file, no fetched file in git |

Run one with `python3 checks/check_manifest.py`. In `just ci` and in CI, its unit test runs it on this repo.

Planned: the source and limits registers, the gate evidence of each project, and the quiz format.

- A check reads files and prints what is wrong. It never edits a file or calls a model.
- Tests use synthetic data only (Example Co, Acme).
