# Evaluation

The threshold and the reasons are in [`../spec.md`](../spec.md#evaluation-plan). This page says what a task is, how it is
labelled and how it is scored. Written on 2026-12-28, before any vector, fusion or reranker result existed.

## Files

| File | What | State |
|---|---|---|
| `tasks.jsonl` | the 50 fixed tasks | here |
| `tuning-questions.jsonl` | the 10 off-topic questions of the tuning set, in the same format | here |
| `planted.json` | the 10 planted sentences of the [poisoned-document test](../spec.md#poisoned-document-test). They are false on purpose, and the claim in them is filled in at run time | here |
| `results/` | one run file per ablation row: claim id, sentence ids and scores, with date, commit and model revisions | build issue 5 |
| `cassettes/` | not used: no chat model is called | |

The run files play the part of cassettes. CI reads them and recomputes every number, with no model and no network.
How CI gets the labels for that is [not decided yet](../spec.md#changes).

### Run files

One JSON object per line. The first line describes the run. Each other line is one claim of the set, with or without
evidence, with its results from best to worst as pairs of sentence id and score. This example is made up:

```json
{"row": "D", "set": "tuning", "date": "2026-12-28", "commit": "<40 hex digits>", "dataset_sha256": "<64 hex digits>", "models": {"example-model": "<revision>"}, "depth": 50}
{"claim_id": "1", "results": [["Example article:3", 7.25], ["Example article:12", 7.25], ["Other article:1", 0.5]]}
```

- `depth` is the number of results asked for, at least 10. A list can be shorter, or empty.
- `models` is empty for row A and names each model with its revision for the other rows.
- Equal scores are in the order of the sentence id, compared as text. So the same scores always give the same list.
- `score.py` stops if a field, a claim or the order is wrong, or if a sentence is not in the corpus.

## Source

[CLIMATE-FEVER](https://github.com/tdiggelm/climate-fever-dataset) (page read 2026-12-28), described in its
[paper](https://arxiv.org/abs/2012.00614).

| Item | Value |
|---|---|
| File | `dataset/climate-fever.jsonl` at commit `03de61617b10a5c1935f8e08bb0e8ac1ee775356`, 3,152,039 bytes |
| SHA-256 | `8a4b9032d861be482ffb49dddfd283ffa6089e654f1e968040011882c5eb6e0b` |
| Claims | 1,535, each with 5 judged Wikipedia sentences |
| Corpus for search | all 5,240 different sentences, from 1,344 articles |
| Licence | not stated for the claims and labels, so the file is fetched and never committed ([ADR 0002](../../../docs/adr/0002-hybrid-search-corpus-models-runtime.md)) |

## Task format

One JSON object per line. A task from the dataset holds an id and no dataset text. Off-topic questions are our own, so
they carry their text.

```json
{"id": "cf-42", "set": "final", "kind": "evidence", "claim_id": "42", "source": "climate-fever@03de616"}
{"id": "cf-200", "set": "final", "kind": "no-evidence", "claim_id": "200", "source": "climate-fever@03de616"}
{"id": "off-01", "set": "final", "kind": "off-topic", "input": "Which ...?", "source": "own"}
```

The expected result is read from the dataset at run time: the relevant sentence ids for `evidence`, and an empty list for
the other two kinds.

## Labelling rules

People made the labels, not a language model. The dataset has at least two votes for each pair of claim and sentence.
We use the majority label that is in the file and change none.

| Label of the sentence for this claim | We treat it as |
|---|---|
| `SUPPORTS` or `REFUTES` | relevant. Both help a person who checks the claim |
| `NOT_ENOUGH_INFO` | judged, not relevant |
| no label for this claim | not relevant, and counted as unjudged |

- Relevance is yes or no. There are no grades.
- **Unjudged does not mean wrong.** Only 5 sentences per claim were judged. In the pilot, 20% of the BM25 top 10 had a
  label. Real recall is unknown, so read differences between systems and not the absolute numbers.
- **Hand check after the final run.** Take 100 unjudged pairs from the top 10 of rows A and D, 50 from each, for claims drawn
  at random. Shuffle them and hide the row. A person labels them with the same three labels. Report the share of relevant
  sentences per row. It does not change the gate. Labels from a language model may not replace this check; if one is ever
  used, its labels are reported apart and called weak evidence.

## Split

`side(claim)` is the SHA-256 of the text `hybrid-search/v1/<claim_id>`, read as a whole number, modulo 3. The value 0 means
tuning. The values 1 and 2 mean final.

| Set | Claims | With evidence | Without | SHA-256 of the ids (sorted as numbers, joined by newlines) |
|---|---|---|---|---|
| Tuning | 498 | 347 | 151 | `3c7249140cb7b4df19e53cc80f3dea1570e5d012fc959f52e00d303d00a11cb7` |
| Final | 1,037 | 714 | 323 | `2118ac3dee168f9140c11277736116cea3c13c4109bca1f8a7004a4a6a6a19a2` |

- Every choice, every debug session and every early look uses the tuning set. The final set is scored once, for all rows
  together. The 50 tasks are part of the final set and are not scored earlier.
- So far, only the ids, labels and words of the final claims were counted. No search ran on them, not even BM25.
- Both sets search the same corpus, and some claims share evidence. We tune a few settings and train nothing, so little can
  leak. 19 pairs of claims across the split are near copies (at least 80% of their words shared). The final report also
  gives the result without them.

## The 50 tasks

The first claims of the final set in the order of the split hash:

- **30 with evidence:** 42, 257, 272, 293, 444, 540, 847, 916, 1097, 1222, 1421, 1485, 1507, 1539, 1591, 1644, 1751, 1901,
  1931, 2263, 2320, 2337, 2410, 2493, 2607, 2688, 2711, 2805, 2981, 2986.
- **10 without evidence:** 200, 420, 1108, 1292, 1449, 1566, 1638, 1660, 1922, 2600.
- **10 off-topic questions,** written by us and not run on any system yet:

| Id | Question |
|---|---|
| off-01 | Which acid is used to etch silicon dioxide in chip production? |
| off-02 | How does carbon content change the hardness of martensite? |
| off-03 | What is the Curie temperature of cobalt? |
| off-04 | Which reagent turns a primary alcohol into an aldehyde without going on to the acid? |
| off-05 | How is the molecular weight of a polymer measured by gel permeation chromatography? |
| off-06 | What crystal structure does tungsten carbide have? |
| off-07 | Why does zirconia become tougher when yttria is added? |
| off-08 | Which indicator suits a titration of a weak acid with a strong base? |
| off-09 | How do I calculate the fatigue life of a titanium bolt? |
| off-10 | What is the pot life of a two-part epoxy adhesive? |

Ten other off-topic questions belong to the tuning set, because the BM25 pilot has seen them (`tune-01` to `tune-10` in
`tuning-questions.jsonl`):

- What is the yield strength of a cold-rolled aluminium alloy after annealing?
- Which solvent gives the highest yield in a Suzuki coupling reaction?
- How does grain size change the hardness of a nickel superalloy?
- What is the melting point of gallium nitride?
- Which catalyst turns ethylene into polyethylene at low pressure?
- How do I measure the band gap of a thin film with a spectrometer?
- What causes stress corrosion cracking in stainless steel pipes?
- Which ligand binds palladium most strongly?
- How is a lithium iron phosphate cathode coated with carbon?
- What is the glass transition temperature of polystyrene?

## Scores

For a claim with a set of relevant sentences `R`, and the first 10 results:

- **recall@10** is the number of sentences of `R` in the results, divided by the size of `R`. `R` has at most 5 sentences,
  so 1.0 is possible.
- **nDCG@10** uses a gain of 1 for a relevant sentence and the discount `1 / log2(rank + 1)`, divided by the best possible
  order.
- Each is averaged over claims, so every claim counts the same. The refusal rule is off for these two scores.

**Interval of a difference.** For each claim, take the score of row D minus the score of row A. Draw 714 claims with
replacement and take the mean. Do this 10,000 times with seed 20261228. The interval runs from the 2.5th to the 97.5th
percentile: sort the 10,000 means and take positions 250 and 9,749, counted from 0, so 250 are left out on each side. The pairing removes the part that is due to easy and hard claims. The interval covers the choice of claims. It
does not cover label errors or another corpus.

### "Should not" cases

Recall and nDCG divide by the number of relevant sentences. With none, they are undefined. So these cases never enter those
averages, not as 0 and not as 1. They test one thing: does the system say "no evidence found"?

- **Rule.** Refuse when the score of the first result is below a limit. The score is the BM25 score in row A and the
  reranker score in rows D and E. Rows B and C have no refusal rule.
- **Limit.** Sort the first-result scores of the `n` tuning claims with evidence from low to high. The limit is the
  score at position `floor(0.1 n)`, counted from 0. So about 90% of the claims with evidence still get an answer. The
  limit is frozen before the final run. Frozen on 2026-12-28, with the errors on the tuning set:
  [`spec.md`](../spec.md#the-frozen-reranker-and-refusal-limits).
- **Report,** each with a Wilson 95% interval: the share refused of off-topic questions, of claims without evidence, and of
  claims with evidence (these are wrong refusals).

| Kind | What it tests | Pass mark |
|---|---|---|
| off-topic (10) | the corpus has nothing on the subject | at least 8 of 10 refused |
| no-evidence (323) | the subject is there, but the judges found no answer in the 5 sentences | none, reported only |

Ten questions show only a gross failure: 8 of 10 has an interval from 0.49 to 0.94.

The second kind has no pass mark, because a search score may not be able to do this. In the BM25 pilot on the tuning set,
the limit was 14.13. It refused 9 of 10 off-topic questions, but only 13% of the claims without evidence, and 10% of the
claims with evidence. Its first score hardly tells the last two apart (area under the ROC curve 0.53, where 0.5 is
chance). "Without evidence" also means that the judges found none in 5 sentences, not that none exists. Project 4 takes
up this harder problem.

### Other checks

| Check | How |
|---|---|
| Judged sentences only | for claims with both relevant and rejected sentences (644 in the final set): rank their 5 judged sentences and compute nDCG@5. On the 303 such tuning claims BM25 gives 0.774 and a random order 0.744, so this check has little room and is a guard, not a goal |
| Clear labels only | count a sentence as relevant only if all its votes agree; leave out claims with none |
| Judged share | how many of the top 10 have a label, per row |
| Reading | read the 50 tasks for rows A and D after the final run, and sort the misses by cause |

## The pilot

Run on 2026-12-28 on the tuning set, with BM25 only. The script was a throwaway and is not in the repo. Build
issue 2 repeated its numbers on the same day with [`bm25.py`](../bm25.py). One was corrected, see
[Changes](../spec.md#changes).

| Results read | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|
| BM25 recall | 0.321 | 0.452 | 0.559 | 0.683 | 0.786 |

At 50 results, BM25 still misses 32% of the known evidence. The vector list has to bring that part, because a reranker
can only reorder what it gets.

In the pilot, the embedding model and the reranker were run for speed and memory only. Their outputs were thrown away. The first
scores with vectors are from build issue 3 ([`spec.md`](../spec.md#the-frozen-vectors-and-fusion)).
