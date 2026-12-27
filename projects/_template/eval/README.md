# Evaluation

- `tasks.jsonl`: one task per line, with an id, the input, the expected result and its source.
- `cassettes/`: recorded model responses. CI replays them.
- `results/`: the output of each kept run, with its date, commit and model ids.

The thresholds are in `../spec.md` and are set before the final run.
