---
number: 2
name: hybrid-search
status: active       # draft | active | shipped | stopped
gate: G1             # last gate passed: G0 to G4
autonomy: none       # what the system may do without a person: none | suggest | act with approval | act
started: 2026-12-28
finished:
---

# Hybrid search

A person who checks climate claims needs the few sentences that support or refute a claim. This project finds them in a
small set of Wikipedia sentences, and measures if vectors and a reranker find more of them than keyword search does.

Keyword search (row A), vectors (row B), their fusion (row C) and the reranker (row D on the fusion, row E on keyword search)
are here. So are the answer "no evidence found" and the check against planted documents. The final evaluation is not. The plan is
in [`spec.md`](spec.md) and the evaluation in [`eval/`](eval/README.md).

## User and problem

- **User:** a fact-checker or a science editor. The input is one claim in plain English. The output is 10 sentences,
  each with its article title. The person reads them and decides. The system gives no verdict.
- **Problem:** claims come from everyday speech and the evidence comes from an encyclopedia. The two often use
  different words for the same thing. A sentence that is not in the list is evidence that the person never sees.

## Why AI

Keyword search (BM25) comes first. It is cheap, and every hit can be explained by the words that match.

**Expectation, to be tested by the baseline run:** BM25 misses evidence that shares few words with the claim. Two kinds
came up when we read misses in the tuning set:

- another name for the same thing, such as "CO2" and "carbon dioxide";
- the same idea in other words, such as dark weather stations and dark paved surfaces that absorb heat.

The first kind needs no AI: one rewrite rule helps, so the baseline has that rule. The second kind is what vectors and a
reranker should add. In a pilot on the tuning set (2026-12-28), the tuned BM25 found 45% of the known evidence in its
first 10 results, and none of it for 122 of 347 claims. So there is room to improve. On the same set, vectors alone find 49%
and the fusion of both finds 55% ([numbers and limits](spec.md#the-frozen-vectors-and-fusion)). With the reranker it is 58%
([numbers and limits](spec.md#the-frozen-reranker-and-refusal-limits)). The final set decides. If the
full system fails there, the result of this project is "use BM25".

## Learning objectives

After this project, a reader can:

1. Build a fair BM25 baseline: choose the tokeniser, `k1` and `b` on a tuning set, and say what each choice changed.
2. Explain why two ranked lists are joined by rank and not by score, and measure what each part adds.
3. Read a paired bootstrap interval, and say which differences a test set of a given size can show.
4. Name the ways relevance labels mislead: sentences nobody judged, a biased pool, and annotators who disagree.
5. Test what a planted document does to a search index, and stop it before it is indexed.

## Run it

From the repo root, with Python 3.12. Row A needs two packages: the stemmer, and PyYAML for the source check. Rows B,
D and E need three more, and the pgvector check a Postgres driver. One file pins all of them. Install it in a virtual environment (about 200 MB):

```sh
python3 -m venv .venv && . .venv/bin/activate
python3 -m pip install --require-hashes -r projects/02-hybrid-search/requirements.txt
```

Row A stops if the stemmer is missing or has another version. Rows B, D and E do the same for their three packages. The tests in `just ci`
need all the packages, but no model, dataset or database.
For `just ci`, follow the [quick start](../../README.md#quick-start): it also needs PyYAML. Then:

```sh
python3 -m data.climate_fever                                  # fetch the pinned dataset (3 MB) and check its SHA-256
python3 -m projects.02-hybrid-search.corpus                    # check the split and the 50 tasks against eval/README.md
python3 -m projects.02-hybrid-search.bm25 /tmp/row-a.jsonl     # row A: search the 498 tuning claims, write a run file
python3 -m projects.02-hybrid-search.embedding                 # fetch the pinned model (134 MB) and check its SHA-256
python3 -m projects.02-hybrid-search.vectors /tmp/row-b.jsonl  # row B: the first run embeds all sentences (over 1 min)
python3 -m projects.02-hybrid-search.fusion /tmp/row-a.jsonl /tmp/row-b.jsonl /tmp/row-c.jsonl   # row C
python3 -m projects.02-hybrid-search.fusion /tmp/row-a.jsonl /tmp/row-b.jsonl --grid   # both constants, no file
python3 -m projects.02-hybrid-search.cross_encoder             # fetch the pinned reranker (92 MB) and check its SHA-256
python3 -m projects.02-hybrid-search.rerank /tmp/row-c.jsonl /tmp/row-d.jsonl   # row D: over 1 min
python3 -m projects.02-hybrid-search.rerank /tmp/row-a.jsonl /tmp/row-e.jsonl   # row E: over 1 min
python3 -m projects.02-hybrid-search.refusal /tmp/row-a.jsonl /tmp/row-d.jsonl /tmp/row-e.jsonl  # limits, both errors
python3 -m projects.02-hybrid-search.poison                    # ten planted sentences, without and with the source check
python3 -m projects.02-hybrid-search.score RUN [BASELINE]      # score a run file, and its gain over a baseline
```

Row A is BM25 with the frozen settings of [`row_a.py`](row_a.py). Its command names the commit in the run file, so it stops
if the code has changes that are not committed. It refuses the final set, which is scored once, in build issue 5.
Measured on 2026-12-28 on the laptop of the spec, three runs: 0.9 s and a peak of 43 MB for the whole command.

Rows B and C follow the same rules. Their settings are frozen in [`row_b.py`](row_b.py) and [`row_c.py`](row_c.py). Row C takes
only runs of rows A and B from the same commit. The models and the vectors are kept in `local/`, outside git. Time and memory are
in the [spec](spec.md#cost-on-this-machine).

Rows D and E follow them too, with the settings of [`row_d.py`](row_d.py) and [`row_e.py`](row_e.py). To score both depths that the
plan allows, make row D with `--depth 50`. Then `rerank` with `--grid` reads that file and scores both, without the model:

```sh
python3 -m projects.02-hybrid-search.rerank /tmp/row-c.jsonl /tmp/row-d50.jsonl --depth 50     # over 3 min
python3 -m projects.02-hybrid-search.rerank /tmp/row-c.jsonl /tmp/row-d50.jsonl --grid /tmp/row-a.jsonl
```

**Source check.** Every row reads its sentences through `corpus.load`. A file gets in only if one row of
[`data/manifest.yaml`](../../data/manifest.yaml) has both its source and its SHA-256. Each other file is named in the log.
The sentences in [`eval/planted.json`](eval/planted.json) are false on purpose, and only the poisoned-document test uses them.

The pgvector check compares Postgres with the exact scan, for every tuning claim. It needs Docker:

```sh
docker compose -f infra/pgvector/compose.yaml up -d --wait
python3 -m projects.02-hybrid-search.pgvector_check
docker compose -f infra/pgvector/compose.yaml down -v          # stop it and delete its data
```

**Run files are not in git yet.** A run file holds claim ids, sentence ids and our scores, which
[ADR 0002](../../docs/adr/0002-hybrid-search-corpus-models-runtime.md) allows. A run of row A does not depend on the labels, so
it shows none. But this one can be made again in seconds, and CI cannot score it without the labels. The run files of the
final set are committed in build issue 5 ([`spec.md`](spec.md#build-issues)).

## Result
