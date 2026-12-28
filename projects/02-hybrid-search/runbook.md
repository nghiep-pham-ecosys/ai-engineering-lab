# Runbook

State on 2026-12-28: rows A, B and C and the pgvector check run. The reranker does not exist yet.

## Start and stop

Search and evaluation are commands that end by themselves ([`README.md`](README.md#run-it)). Only Postgres stays running, until
`docker compose -f infra/pgvector/compose.yaml down -v`. Only the pgvector check needs it.

## Check that it works

`python3 -m projects.02-hybrid-search.corpus` checks the dataset and the split. Then make rows A, B and C and compare their
scores with the [spec](spec.md#the-frozen-vectors-and-fusion).

## When it fails

| Sign | Likely cause | What to do |
|---|---|---|
| The dataset checksum differs | a cut download, or another commit | delete the file and fetch the pinned commit again; never change the checksum to make it pass |
| Row B uses more than 1 GB | batches too large | use batches of 8. Batches of 32 used 1.7 GB |
| Row B embeds all sentences again | a setting, a package version or the dataset changed, or `local/vectors.npz` is gone | nothing: this is wanted, and takes over 1 min |
| The pgvector check says "connection refused" | Postgres is not running | start it with the Compose file |
| Row C says "another commit" | the code changed after row A or B was made | make rows A and B again |
| The reranker uses more than 1 GB | batches too large or texts of very different length | use batches of 10. Batches of 50 used 1.8 to 2.8 GB |
| `Tokenizer` has no attribute `enable_truncation` | code written for `tokenizers` 0.x runs on 1.x | use the pinned version and its interface (`compile()`, then `encode_batch`) |

## Limits

- **Memory:** row B peaks at 741 MB in batches of 8 (2026-12-28). In the pilot, reranking peaked at 412 MB in batches of 10.
  The models run in separate processes. Check `free -m` first and keep 1.5 GB free.
- **Time:** 68 to 78 s to embed the corpus and about 0.5 s per claim to rerank 50 sentences, with 4 CPU threads.
- **Network:** needed once, to fetch the dataset and the models. After that a provider outage has no effect.
- **Rate limits:** none, because no API is called.
