# ai-engineering-lab

Small, tested LLM systems built in the open, with climate, materials and chemistry data.

Status: **active** · Area: `lab` · Part of the [`nghiep-pham-ecosys`](https://github.com/nghiep-pham-ecosys) workspace.

Eleven small projects, one at a time: search, RAG that can refuse, graphs, MCP, memory, agent teams, durable workflows,
evaluation, safety and routing. Each one ships with a baseline, a measured result and a lesson. The list and the order
are in [`projects/`](projects/README.md). The frame is here, and [`core/`](core/README.md) can call a model,
replay recorded answers and keep a token budget. No project is built yet.

## Quick start

```sh
mise install   # just, gitleaks and actionlint at the pinned versions (.mise.toml)
python3 -m venv .venv && . .venv/bin/activate   # Python 3.12
python3 -m pip install pyyaml==6.0.1
python3 -m pip install --require-hashes -r projects/02-hybrid-search/requirements.txt
just ci        # unit tests, workflow lint and secret scan, the same as CI
```

The tests need these packages: PyYAML for the data manifest, and the pinned packages of project 2. They need no model, dataset
or database.

## Layout

| Path | What |
|---|---|
| `project.yaml` | project card: name, area, status, stack, highlights, links, visibility |
| `CLAUDE.md` | agent notes; the workspace rules in `ecosys` apply |
| `.github/workflows/` | `ci` (jobs `test`, `gitleaks`, `actionlint`, aggregate `ci-result`) and `pr-title` |
| `projects/` | one folder per project, in build order; `_template/` is the start of each one |
| `core/` | code that two or more projects share: chat client, cassette replay, token limiter |
| `checks/` | repo checks that CI runs |
| `data/` | small open data files and their manifest |
| `infra/` | local services as Docker Compose files |
| `docs/adr/` | decisions made while building |
| `tests/` | unit tests (`unittest`; PyYAML for the data manifest, the packages of project 2) |
| `.copier-answers.yml` | answers for `copier update` from `tmpl-project`; do not edit by hand |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

Code is under the [MIT licence](LICENSE). Text, images and other media are under
[CC BY 4.0](LICENSE-content). Third-party material and its licences are listed in [NOTICE](NOTICE).
