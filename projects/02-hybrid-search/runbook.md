# Runbook

State on 2026-12-28: there is nothing to start yet. This page holds what was measured while planning.

## Start and stop

Comes with the build issues. Search and evaluation are commands that end by themselves. Only Postgres stays running.

## Check that it works

Comes with build issue 1: checksum of the dataset, then the counts of the split.

## When it fails

| Sign | Likely cause | What to do |
|---|---|---|
| The dataset checksum differs | a cut download, or another commit | delete the file and fetch the pinned commit again; never change the checksum to make it pass |
| The reranker uses more than 1 GB | batches too large or texts of very different length | use batches of 10. Batches of 50 used 1.8 to 2.8 GB |
| `Tokenizer` has no attribute `enable_truncation` | code written for `tokenizers` 0.x runs on 1.x | use the pinned version and its interface (`compile()`, then `encode_batch`) |

## Limits

- **Memory:** embedding peaked at 516 MB and reranking at 412 MB in batches of 10, in separate processes (2026-12-28). Check
  `free -m` first and keep 1.5 GB free.
- **Time:** about 1.5 min to embed the corpus and about 0.5 s per claim to rerank 50 sentences, with 4 CPU threads.
- **Network:** needed once, to fetch the dataset and the models. After that a provider outage has no effect.
- **Rate limits:** none, because no API is called.
