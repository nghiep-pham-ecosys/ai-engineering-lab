# checks

Repo checks that CI runs. Python stdlib plus PyYAML, each with `unittest` tests.

Planned: the data manifest, the source and limits registers, the gate evidence of each project, and the quiz format.

- A check reads files and prints what is wrong. It never edits a file or calls a model.
- Tests use synthetic data only (Example Co, Acme).
