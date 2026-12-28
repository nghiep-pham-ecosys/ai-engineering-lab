# Runbook

State on 2026-12-28: rows A to E, the refusal check, the poisoned-document test and the pgvector check run on the tuning set. The
final evaluation does not exist yet.

## Start and stop

Search and evaluation are commands that end by themselves ([`README.md`](README.md#run-it)). Only Postgres stays running, until
`docker compose -f infra/pgvector/compose.yaml down -v`. Only the pgvector check needs it.

## Check that it works

`python3 -m projects.02-hybrid-search.corpus` checks the dataset and the split. Then make rows A to E and compare
their scores with the [spec](spec.md#the-frozen-reranker-and-refusal-limits). `refusal` stops with an error if a limit is not the
frozen one. `poison` stops with an error if a planted sentence is in the index.

## When it fails

| Sign | Likely cause | What to do |
|---|---|---|
| The dataset checksum differs | a cut download, or another commit | delete the file and fetch the pinned commit again; never change the checksum to make it pass |
| Row B uses more than 1 GB | batches too large | use batches of 8. Batches of 32 used 1.7 GB |
| Row B embeds all sentences again | a setting, a package version or the dataset changed, or `local/vectors.npz` is gone | nothing: this is wanted, and takes over 1 min |
| The pgvector check says "connection refused" | Postgres is not running | start it with the Compose file |
| Row C, D or E says "another commit" | the code changed after its input was made | make rows A, B and C again |
| The log says "refused" and a file name | the file is not in `data/manifest.yaml` with this source and SHA-256 | wanted for an unknown file. Add a row only for a file that a person has checked; never to make the line go away |
| `refusal` says "a limit is not the frozen one" | a run file of another depth or model, or changed code | make the runs again. Do not change the limit: a new one needs a dated line in the spec |
| The reranker uses more than 1 GB | batches too large or texts of very different length | use batches of 10. Batches of 50 used 1.8 to 2.8 GB |
| `Tokenizer` has no attribute `enable_truncation` | code written for `tokenizers` 0.x runs on 1.x | use the pinned version and its interface (`compile()`, then `encode_batch`) |

## Limits

- **Memory:** row B peaks at 741 MB in batches of 8 (2026-12-28). Rows D and E peak at 0.62 GB in batches
  of 10. The refusal check and the poisoned-document test load both models and peak at 0.7 GB. Check `free -m` first and keep 1.5 GB free.
- **Time:** 68 to 78 s to embed the corpus and about 0.2 s per claim to rerank 20 sentences, with 4 CPU
  threads: 1.5 to 2 min for row D on the tuning set, and the same for row E.
- **Network:** needed once, to fetch the dataset and the models. After that a provider outage has no effect.
- **Rate limits:** none, because no API is called.
