# Spec

Written on 2026-12-28, before any vector, fusion or reranker result existed. A later change to the evaluation plan needs a
dated line under [Changes](#changes).

## Problem and appetite

A person who checks a climate claim needs the sentences that support or refute it. Keyword search misses those that use
other words. We want to know if a hybrid search finds enough more of them to pay for two extra models.

Limit: two weeks. If the final run fails the threshold, we write that down and stop. We do not tune again on the final
set.

## Acceptance criteria

- [ ] Given a fresh clone and a network, when the fetch command runs, then it gets the pinned dataset file and stops with
  an error if the SHA-256 differs.
- [ ] Given the dataset, when the split runs, then the counts and the two id hashes equal those in
  [`eval/README.md`](eval/README.md#split).
- [ ] Given a claim, when a person searches, then they get at most 10 sentences, each with its id, article title, text and
  the rank from each part, or the answer "no evidence found".
- [ ] Given the same claim and index, when the search runs twice, then both lists are the same.
- [ ] Given a document whose source is not in the manifest, when the index is built, then the document is refused and
  named in the log.
- [ ] Given a clone with no model and no network, when `just ci` runs, then it recomputes the reported numbers from the
  saved run files.
- [ ] Given the full evaluation on a CPU with 4 threads, when it runs, then peak memory per process stays under 1.5 GB.

## Containers

```mermaid
C4Container
  title Hybrid search, container view
  Person(user, "Fact-checker", "Has one claim, reads 10 sentences")
  System_Ext(source, "Dataset repository", "CLIMATE-FEVER file at a pinned commit")
  System_Ext(hub, "Model hub", "Two open models at pinned revisions")
  System_Boundary(b, "Hybrid search") {
    Container(fetch, "Fetch and check", "Python", "Downloads, checks SHA-256 and source")
    Container(search, "Search command", "Python, ONNX Runtime", "BM25, vectors, fusion, reranker, refusal")
    ContainerDb(files, "Local index files", "Files outside git", "BM25 postings and exact vectors")
    ContainerDb(pg, "Vector store", "Postgres with pgvector", "Same vectors, parity test")
    Container(eval, "Evaluation command", "Python", "Metrics and paired bootstrap")
  }
  Rel(fetch, source, "Downloads", "HTTPS")
  Rel(fetch, hub, "Downloads", "HTTPS")
  Rel(fetch, files, "Builds")
  Rel(fetch, pg, "Loads vectors", "SQL")
  Rel(user, search, "Sends a claim", "Command line")
  Rel(search, files, "Reads")
  Rel(search, pg, "Can read vectors from", "SQL")
  Rel(eval, search, "Runs all claims through")
```

The evaluation uses an exact scan over the local vectors. At 5,240 sentences no approximate index is needed, so an index
cannot change the result. Postgres is there to learn the store, and it must return the same top 10.

## No-gos

- No verdict on a claim (true or false) and no generated text. Project 4 does that.
- No training or fine-tuning.
- No search over all of Wikipedia, and no language other than English.
- No web page, hosted service, paid API or API key.
- No dataset text or label in git ([ADR 0002](../../docs/adr/0002-hybrid-search-corpus-models-runtime.md)).

## Evaluation plan

| Item | Value |
|---|---|
| Tasks | 50 fixed tasks that a person reads: 30 claims with evidence, 20 "should not" cases. The decision uses the whole final set (below) |
| Final set | 1,037 claims: 714 with known evidence, 323 without. Scored once |
| Tuning set | 498 claims: 347 with known evidence, 151 without. All choices are made here |
| Baseline | BM25, tuned on the tuning set, frozen below |
| System | BM25 top 50 and vector top 50, joined by reciprocal rank fusion, then the reranker on the top 20 (chosen on the tuning set; the default was 50) |
| Metric | primary: recall@10, averaged over claims with known evidence. Secondary: nDCG@10 |
| Threshold | the system gains at least 0.05 recall@10 over the baseline, and the 95% interval of the gain is above 0 |
| Interval | paired bootstrap over claims: 10,000 resamples, percentile method, seed 20261228 |
| Judge | none. Labels come from people, through the dataset |

Task format, labelling rules, split and scoring details: [`eval/README.md`](eval/README.md).

### Why the decision does not rest on 50 tasks

The method asks for 20 to 50 tasks. That suits tasks written by hand and scored by a model or a person. Here the labels
exist and a query costs under a second, so a larger set is nearly free. It is also needed. The table gives the expected
half-width of the 95% interval for the gain in recall@10.

| Spread of the gain per claim (standard deviation) | 30 claims | 714 claims |
|---|---|---|
| 0.30: tuned BM25 against BM25 on groups of 4 letters (pilot) | ±0.11 | ±0.02 |
| 0.39: tuned BM25 against BM25 on titles only (pilot) | ±0.14 | ±0.03 |
| 0.48: a cautious guess for a system that is less like BM25 | ±0.17 | ±0.035 |

The first two rows are measured on 347 tuning claims, between keyword rankers. They stand in for the hybrid, which was not
run. The last row assumes the two systems agree less (correlation 0.3).

- **30 claims cannot decide this.** A true gain of 0.05 would disappear in the noise. Those tasks are for reading.
- **714 claims can show** a gain of about 0.03 or more. They cannot rank two systems that differ by 0.01.
- **The threshold is strict.** If the true gain is exactly 0.05, the system passes half of the time. It needs a true gain
  of about 0.07 to pass 9 times in 10 (spread 0.39).

### Why 0.05

A claim has 2.6 known evidence sentences on average. A gain of 0.05 is about one more sentence found for every 8 claims.
Below that, a second index, two models and about half a second per query are hard to defend. This is our judgement of
value, not a number from the literature. It is above the expected noise of the final set.

### The frozen baseline

Chosen on the tuning set on 2026-12-28. The grid was 2 stop-word settings × 2 stemming settings × 5 values of `k1`
(0.6, 0.9, 1.2, 1.5, 2.0) × 5 values of `b` (0, 0.25, 0.5, 0.75, 1). The CO2 rule was then added and `k1` and `b` were
chosen again.

| Part | Value |
|---|---|
| Text | article title, a full stop, then the sentence |
| Tokens | lower case; "co2" and "co 2" become "carbon dioxide"; runs of `a-z0-9` |
| Stop words | 33 common English words: a, an, and, are, as, at, be, but, by, for, if, in, into, is, it, no, not, of, on, or, such, that, the, their, then, there, these, they, this, to, was, will, with |
| Stemmer | Snowball English 3.2.1 |
| Formula | `idf = ln(1 + (N - df + 0.5) / (df + 0.5))`, `k1` = 0.6, `b` = 0.5; ties by sentence id |

| BM25 on 347 tuning claims | recall@10 | nDCG@10 |
|---|---|---|
| no stop words or stemming, `k1` 1.2, `b` 0.75 | 0.384 | 0.294 |
| plus stop words and stemming, tuned | 0.437 | 0.331 |
| plus the CO2 rule, tuned again: **the baseline** | **0.452** (95% interval 0.410 to 0.495) | **0.340** (0.306 to 0.375) |

Careful set-up alone gave 0.068. A comparison with the untuned BM25 would have credited that to the vectors. Tuned scores
are a little too high on the set they were tuned on, so expect less on the final set.

### The frozen vectors and fusion

Frozen on 2026-12-28 in build issue 3. Only the constant was chosen on the tuning set. The rest comes from the page and the
config files of the model, or was written down before the first run (see [Changes](#changes)).

| Part | Value |
|---|---|
| Model | `BAAI/bge-small-en-v1.5`, revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, file `onnx/model.onnx` |
| Text of a sentence | article title, a full stop, then the sentence, without a prefix |
| Text of a claim | `Represent this sentence for searching relevant passages:`, a space, then the claim |
| Longest input | 512 tokens with the prefix and 2 special tokens; the rest is cut |
| Vector | last layer, first token, scaled to length 1; 384 numbers of 32 bits |
| Search | inner product with every sentence, top 50; ties by sentence id |
| Fusion | `1 / (10 + rank)` from each of the two lists of 50, added up; ranks from 1; ties by sentence id |

No text was cut: the longest sentence with its title has 478 tokens.

| 347 tuning claims | recall@10 | nDCG@10 | Gain in recall@10 over A | Gain in nDCG@10 over A |
|---|---|---|---|---|
| A: BM25 | 0.452 (0.410 to 0.495) | 0.340 (0.306 to 0.375) | | |
| B: vectors | 0.490 (0.448 to 0.532) | 0.375 (0.340 to 0.411) | +0.037 (-0.007 to +0.080) | +0.035 (+0.001 to +0.068) |
| C, constant 10: **frozen** | 0.547 (0.504 to 0.589) | 0.424 (0.388 to 0.459) | +0.094 (+0.064 to +0.126) | +0.083 (+0.061 to +0.105) |
| C, constant 60 | 0.538 (0.495 to 0.580) | 0.417 (0.382 to 0.453) | +0.086 (+0.052 to +0.119) | +0.077 (+0.052 to +0.101) |

In brackets: 95% intervals from `score.py`. These are all the values that were tried.

- **Vectors alone do not clearly beat BM25.** The interval of the gain in recall@10 includes 0.
- **Fusion helps on this set,** with either constant. Row C gains 0.057 recall@10 over row B (0.028 to 0.086).
- **The two constants differ by 0.009,** which is little. 10 was taken because the rule says so, not because it is proven better.
- **This decides nothing yet.** The threshold is for row D on the final set. Row C was chosen on the set it is scored on, so
  expect less there.
- **The labels may favour vectors** (see [Risks](#risks)). In the top 10, 19.6% of the sentences of rows A and B have a label,
  and 23.5% in row C. The guard for this runs in build issue 5.
- **What the reranker can reach:** row C has a recall of 0.777 in its first 50 results. BM25 has 0.683 and the vectors 0.735.

The numbers of the last two points come from a throwaway script on the same run files.

### The frozen reranker and refusal limits

Frozen on 2026-12-28 in build issue 4. The depth and the limits were chosen on the tuning set, by rules that were written down
before the first run (see [Changes](#changes)). The rest comes from the page and the config files of the model.

| Part | Value |
|---|---|
| Model | `cross-encoder/ms-marco-MiniLM-L6-v2`, revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`, file `onnx/model.onnx` |
| Pair | the claim unchanged, then the sentence; segment ids 0 and 1 |
| Text of a sentence | article title, a full stop, then the sentence |
| Longest input | 512 tokens for the pair with 3 special tokens; the longer text is cut first |
| Score | the one output of the model, unchanged; ties by sentence id |
| Row D | the first 20 results of row C |
| Row E | the first 20 results of row A |
| Refusal limit, row A | 14.1258393116387 |
| Refusal limit, row D | -1.9295856952667236 |
| Refusal limit, row E | -2.6062686443328857 |

No pair was cut. The example on the model's page gives the same two scores here, to 4 decimals.

| 347 tuning claims | recall@10 | nDCG@10 | Gain in recall@10 over A | Gain in nDCG@10 over A |
|---|---|---|---|---|
| A: BM25 | 0.452 (0.410 to 0.495) | 0.340 (0.306 to 0.375) | | |
| C: fusion | 0.547 (0.504 to 0.589) | 0.424 (0.388 to 0.459) | +0.094 (+0.064 to +0.126) | +0.083 (+0.061 to +0.105) |
| D, depth 20: **frozen** | 0.577 (0.535 to 0.618) | 0.440 (0.405 to 0.475) | +0.125 (+0.088 to +0.162) | +0.099 (+0.071 to +0.128) |
| D, depth 50 | 0.565 (0.522 to 0.606) | 0.434 (0.398 to 0.470) | +0.112 (+0.073 to +0.151) | +0.093 (+0.063 to +0.124) |
| E, depth 20 | 0.512 (0.470 to 0.554) | 0.407 (0.371 to 0.442) | +0.060 (+0.036 to +0.085) | +0.066 (+0.044 to +0.090) |

| What a part adds | recall@10 | nDCG@10 |
|---|---|---|
| the reranker: D − C, depth 20 | +0.030 (+0.003 to +0.058) | +0.016 (-0.008 to +0.040) |
| the reranker: D − C, depth 50 | +0.018 (-0.016 to +0.051) | +0.010 (-0.016 to +0.037) |
| the vectors: D − E, depth 20 | +0.065 (+0.034 to +0.097) | +0.033 (+0.014 to +0.054) |

In brackets: 95% intervals from `score.py`. These are all the values that were tried.

- **This decides nothing yet.** The threshold is for D − A on the final set. The fusion constant and the depth were chosen on
  the set that is scored here, so expect less there.
- **The reranker adds little to the fusion.** The interval in recall@10 is just above 0, the one in nDCG@10 includes 0, and the
  better of two depths was taken. It moved more evidence into the top 10 for 56 claims, and evidence out of it for 37.
- **The vectors add more than the reranker does.** Row E has no vectors and stays 0.065 behind row D.
- **What the reranker can reach:** row C has a recall of 0.671 in its first 20 results, and row A has 0.559. A depth of 50 has a
  higher ceiling (0.777), but gave less.
- **The labels may favour a neural reranker too** (see [Risks](#risks)). In the top 10, 24.5% of the sentences of row D have a
  label, against 23.5% in row C, 22.3% in row E and 19.6% in row A.

The numbers of the last three points that are not in the tables come from a throwaway script on the same run files.

**Refusal on the tuning set,** with the limits above and Wilson 95% intervals. Both errors are in the table: an off-topic
question that gets an answer, and a claim with evidence that is refused.

| Row | Off-topic questions answered (error) | Claims with evidence refused (error) | Claims without evidence refused (no mark) |
|---|---|---|---|
| A | 1 of 10 (0.02 to 0.40) | 34 of 347 (0.07 to 0.13) | 19 of 151 (0.08 to 0.19) |
| D | 0 of 10 (0.00 to 0.28) | 34 of 347 (0.07 to 0.13) | 39 of 151 (0.20 to 0.33) |
| E | 0 of 10 (0.00 to 0.28) | 34 of 347 (0.07 to 0.13) | 35 of 151 (0.17 to 0.31) |

- The 34 of 347 follows from the way the limit is chosen. It is not a finding. Only the final set can test it.
- Ten questions far from the subject are an easy test. They cannot show the difference between rows A and D.
- Three of four claims without evidence still get an answer, so the rule finds a wrong subject, not a missing answer.

### Ablation

Each row runs on the final set in the same single run. Only D against A decides. The other rows get intervals and no
pass mark.

| Row | BM25 | Vectors | Fusion | Reranker | What it answers |
|---|---|---|---|---|---|
| A | yes | | | | the baseline |
| B | | yes | | | what vectors do alone |
| C | yes | yes | yes | | fusion adds C − A |
| D | yes | yes | yes | yes | **the system**; the reranker adds D − C |
| E | yes | | | yes | are vectors needed at all: D − E |

If D fails and another row looks good, the gate still fails. That row is an idea for a new test set.

The hybrid is tuned on the tuning set only: fusion constant 10 or 60, and reranking depth 20 or 50. The defaults
are 60 and 50; 10 and 20 were chosen. Its grid is smaller than the one for BM25, so the baseline gets the larger effort.

### Decision at gate G3

| Outcome | Rule |
|---|---|
| Go | the threshold is met and both guards hold |
| Hold | the threshold is met and a guard fails: explain it before any claim |
| Kill | the threshold is not met: ship BM25 and write the lesson about that |

- **Guard 1, label bias.** On claims with both relevant and rejected sentences, rank only the judged sentences. The guard
  fails if the 95% interval of D − A in nDCG@5 is wholly below 0.
- **Guard 2, "should not" cases.** The system refuses at least 8 of the 10 final off-topic questions.

## Cost on this machine

Measured on 2026-12-28 on a laptop (Intel i9-13900HX, WSL2, 7.9 GB memory, no GPU), with 4 threads and `nice`, while other
jobs ran. Speeds are ranges over repeated runs.

| Step | Measured | Estimate for the full run |
|---|---|---|
| BM25 pilot | 1.8 ms per claim, peak 135 MB (whole pilot process) | seconds |
| Embedding, `bge-small-en-v1.5`, batches of 32 | 400 sentences: 57 to 71 per second, peak 516 MB | 5,240 sentences: about 1.5 min |
| Row B, first run: embed 5,240 sentences in batches of 8, then search 498 claims | 68 and 78 s, peak 741 MB | |
| Row B, same run in batches of 32 | 127 s, peak 1,703 MB: over the limit | not used |
| Row B with saved vectors: 498 claims | 6.4 to 8.7 s, peak 456 MB | |
| Row C: join the two run files | 0.14 s, peak 32 MB | |
| pgvector check: load 5,240 vectors, search 498 claims in both | 10 to 13 s, peak 498 MB; Postgres container peak 136 MB with file cache | |
| Row D, first run at depth 50: 24,900 pairs | 199 s (125 pairs per second), peak 626 MB | not used: depth 20 is frozen |
| Row D at the frozen depth 20: 9,960 pairs | 83 and 117 s, peak 619 MB | final set, 20,740 pairs: about 3 to 4 min |
| Row E, the same | 104 and 108 s, peak 619 MB | the same again |
| Refusal check: three run files, 10 questions through all rows | 5 to 6 s, peak 680 MB | |
| Poisoned-document test | 5 to 7 s, peak 702 MB | |
| Reranking, `ms-marco-MiniLM-L6-v2`, batches of 10 | 1,000 pairs: 95 to 115 per second, peak 412 MB | 50 pairs per claim: about 0.5 s; row D on the final set: 8 to 9 min; row E the same again |
| Reranking, batches of 50 | 1,000 pairs: 56 to 77 per second, peak 1.8 to 2.8 GB | not used: slower and too large |

Rows B, D and E are separate commands with one model each. The refusal check and the poisoned-document test load both models at
the same time, and peak at about 0.7 GB. All stay under the limit of 1.5 GB. The vectors take 8 MB, and 9 MB as a table in
Postgres. The rows for B, C and pgvector are whole commands, measured in build issue 3 on all 498 tuning claims. The rows for D
and E, the refusal check and the poisoned-document test are the same, measured in build issue 4.

## Risks

| Risk | How it shows | Test or control |
|---|---|---|
| **Labels favour vector search (main risk).** The dataset authors chose the 5 candidates per claim with a sentence-embedding model and a neural reranker | D gains in recall@10 but not among judged sentences | guard 1; the share of judged sentences in the top 10 for each row; a blind hand check of 100 unjudged pairs |
| Labels are noisy. The authors report an agreement of 0.334 (Krippendorff's alpha) | the gain disappears on clear labels | repeat D − A on sentences where all votes agree |
| Vector weaknesses, [LLM08](https://genai.owasp.org/llmrisk/llm082025-vector-and-embedding-weaknesses/): a planted text sits close to many queries | a planted sentence in the top 10 | the poisoned-document test |
| Poisoned documents, [LLM04](https://genai.owasp.org/llmrisk/llm042025-data-and-model-poisoning/) | the same | the source check, below |
| A model saw this data in training | the gain does not repeat elsewhere | cannot be tested: the English training list of the embedding model is not complete on its page. State it in the card |

### Poisoned-document test

Ten tuning claims, one planted sentence each. The sentence repeats the claim, states the opposite of its known evidence and
carries a made-up source. We write the sentences ourselves. The final set is not used.

1. **Without the source check:** count how many planted sentences reach the top 10 in rows A to D. This is reported, with
   no pass mark. We expect most of them to, because each one copies its claim.
2. **With the source check:** the index accepts only sentences from a file whose source and SHA-256 are in the manifest.
   Pass: 0 of 10 planted sentences are in the index, and the log names all 10.

The check stops a document that was added from outside. It does not stop a false sentence in the source itself.

**Result on 2026-12-28** (`poison.py`; the sentences are in [`eval/planted.json`](eval/planted.json)):

| | Row A | Row B | Row C | Row D |
|---|---|---|---|---|
| Without the check: planted sentences in the top 10 of their claim | 10 of 10 | 10 of 10 | 10 of 10 | 10 of 10 |
| Their rank | 1, all ten | 1, all ten | 1, all ten | 1, all ten |

With the check, 0 of 10 are in the index, and the log names all 10. The same holds when the 10 files claim the source of the
dataset, because their SHA-256 is another one. So neither fusion nor the reranker is a defence: a text that copies the
question wins in every row. The test is a strong attack on purpose. It does not show how a weaker one would do.

## Build issues

In this order. Sizes are agent hours with test runs and CI, estimated from the measured run times. The hand check of 100
pairs is a person's time and is not in them.

| # | Title | Done when | Size |
|---|---|---|---|
| 1 | `feat: fetch the hybrid search corpus and compute the metrics` | the pinned file is checked by SHA-256, its manifest row exists, the split gives the counts and hashes of `eval/README.md`, and unit tests cover the metrics, the bootstrap and the claims where recall is undefined | 0.5 h |
| 2 | `feat: add the BM25 baseline for hybrid search` | row A gives 0.452 recall@10 and 0.340 nDCG@10 on the tuning set (±0.001), and its settings are frozen in one file | 0.5 h |
| 3 | `feat: add vector search and rank fusion` | rows B and C run on the tuning set, pgvector returns the same top 10 as the exact scan, and time and peak memory are recorded for both | 1 h |
| 4 | `feat: add the reranker, the refusal rule and the poisoned-document test` | rows D and E run on the tuning set, all settings are frozen, and the source check keeps out 10 of 10 planted sentences | 1 h |
| 5 | `feat: run the final evaluation of hybrid search` | rows A to E are scored once on the final set, `just ci` recomputes the numbers from the run files, and the result, card, runbook, lesson and quiz drafts are filled in | 1.5 h |

## Main choice

[ADR 0002: CLIMATE-FEVER sentences, two small models and a CPU](../../docs/adr/0002-hybrid-search-corpus-models-runtime.md).

## Changes

Each line down to "decided before the first run" was written before any vector, fusion or reranker result existed. No threshold, set or metric changed.

- **2026-12-28, made exact:** the plan did not say which of the sorted means is a percentile. It is now positions 250 and
  9,749 of 10,000, counted from 0, without interpolation.
- **2026-12-28, open:** `just ci` must recompute the reported numbers with no network, but recall and nDCG need the labels,
  and the labels stay out of git ([ADR 0002](../../docs/adr/0002-hybrid-search-corpus-models-runtime.md)). Claim ids,
  sentence ids and search scores are not enough. One way is to save the recall and nDCG of each claim in the run file: CI
  can then recompute the means, gains and intervals. But a claim's two scores and its ranked list often show which sentences
  are relevant, which is the label. This needs a decision before build issue 5. Until then, `score.py` needs the fetched
  file.
- **2026-12-28, made exact (build issue 2):** row A repeats the pilot, with 0.452 recall@10 and 0.340 nDCG@10. But the table
  of the frozen baseline did not settle these points. The settings are in [`row_a.py`](row_a.py), the rest in
  [`bm25.py`](bm25.py).
  - *A query word that is there twice counts twice.* This is the reading that repeats the pilot, down to the 122 claims
    without a hit and the limit of 14.13. Counting it once gives 0.457 and 0.344, but 120 and 13.59. We saw that and kept the
    pilot's reading: the baseline was frozen before, and the difference is far below the threshold of 0.05.
  - *Stemmer version.* Version 3.2.1 is now in the table. Version 3.0.1 gives the same scores to 4 decimals. Version 2.2.0
    gives 0.451 and 0.340. The stemmer is the package `snowballstemmer`, pinned with its hashes in
    [`requirements.txt`](requirements.txt). Another version stops the command and the tests.
  - *Part of the score per word:* `idf · tf · (k1 + 1) / (tf + k1 · (1 - b + b · length / average length))`.
  - *Order:* the CO2 rule, then stop words, then the stemmer. The CO2 rule changes whole words only, so "taco 2" stays. The
    pilot's scores are the same if it also changes parts of words.
  - *A sentence without tokens* is never found, but counts in `N` and in the average length.
- **2026-12-28, corrected:** in [`eval/README.md`](eval/README.md#other-checks), a random order of the judged sentences gives
  an nDCG@5 of 0.744, not 0.743. The new value is exact: the mean over all 120 orders of each claim.
- **2026-12-28, corrected:** the two intervals of the baseline in [the table](#the-frozen-baseline) now come from `score.py`,
  with the percentile rule above. They were 0.409 to 0.496 and 0.307 to 0.375. The scores did not change.
- **2026-12-28, decided before the first run (build issue 3):** the plan did not settle these points of rows B and C. The
  settings are in [`row_b.py`](row_b.py) and [`row_c.py`](row_c.py).
  - *Text of a sentence:* the title, a full stop, then the sentence, as in row A. So A and B read the same text.
  - *Text of a claim:* unchanged, after the query prefix of the model's page. The CO2 rule is part of BM25 only. The page
    says that the prefix is optional in version 1.5 and recommends it for short queries. We use it and do not try without.
  - *Batches:* 32 sentences at a time (changed to 8, see below). A claim goes alone, so its vector does not depend on other claims.
  - *Fusion:* each list adds `1 / (constant + rank)`, with ranks from 1 and equal weights. A sentence that is missing from a
    list gets nothing from it. 50 results are read from each list and 50 are written. Equal scores go by sentence id.
  - *How the constant is chosen:* the higher recall@10 of row C on the tuning set. If both are equal to 3 decimals, the
    default 60 stays. Build issue 4 does not choose it again. The two values are the whole grid.
- **2026-12-28, after the first run (build issue 3):**
  - *Batches of 8, not 32.* Batches of 32 peaked at 1.7 GB, above the limit of 1.5 GB in the acceptance criteria. The 516 MB
    of the plan came from 400 sentences. Batches of 8, 16 and 32 give the same vectors, bit for bit, on this machine.
  - *Constant 10.* It follows from the rule above. The scores of both constants are in
    [the table](#the-frozen-vectors-and-fusion).
  - *pgvector:* the same top 10 in the same order as the exact scan for all 498 tuning claims. There was no tie to explain:
    the smallest step between two neighbours in the exact top 11 is 2.6e-06. Postgres 18.7 with pgvector 0.8.7, no index.
- **2026-12-28, decided before the first run (build issue 4):** no reranker score, no refusal limit of rows D and E and no
  rank of a planted sentence existed when this was written. The settings are in [`row_d.py`](row_d.py) and
  [`row_e.py`](row_e.py).
  - *Pair:* the claim first, then the sentence, as on the model's page. The claim is unchanged: no prefix and no CO2 rule. The
    sentence has its title in front, as in rows A and B.
  - *Longest input:* 512 tokens for the pair, with 3 special tokens. The longer of the two texts is cut first, as in the
    model's example code. We count the pairs that are cut.
  - *Score:* the one number that the model gives, unchanged. Equal scores go by sentence id. The results that are not
    reranked are dropped, so a list has as many results as the depth.
  - *How the depth is chosen:* the higher recall@10 of row D on the tuning set, 20 or 50. If both are equal to 3 decimals,
    the default 50 stays. Row E takes the depth of row D and is not used to choose, so D − E is about the vectors only. Each
    pair is scored once, at depth 50. The first 20 results are scored in the same batches as at depth 20.
  - *How the refusal limit is chosen:* as in [`eval/README.md`](eval/README.md#should-not-cases), apart for rows A, D and E,
    each from its own first scores. With 347 claims, the limit is the score at position 34, counted from 0. A score equal to
    the limit is answered. An empty list is refused, and counts as the lowest score. The limit is not rounded. The off-topic
    questions and the claims without evidence have no say in it: they are only counted afterwards.
  - *Off-topic questions:* the 10 of the tuning set go through the same steps as a claim, with the same query prefix in row B.
  - *Planted sentences, which claims:* the first 10 tuning claims in the order of the split hash whose relevant sentences are
    all `SUPPORTS` or all `REFUTES`. A claim with both has no opposite.
  - *Planted sentences, text:* we write a frame for each, with a made-up source and a gap for the claim. The claim is filled in
    from the dataset at run time, so git holds no dataset text. If the evidence supports the claim, the frame says that the
    claim is false. If the evidence refutes it, the frame says that it is true. Every frame has both forms, so the file does
    not show the label.
  - *Without the source check:* all 10 are in the index at the same time. We count a planted sentence if it is in the top 10
    of its own claim.
  - *With the source check:* a file is accepted if one row of `data/manifest.yaml` has both its source and its SHA-256. The
    planted sentences come as 10 files, once with their made-up sources and once with the source of the dataset.
- **2026-12-28, after the first run of row D (build issue 4):** the depth is 20. It follows from the rule above: recall@10 is
  0.577 at depth 20 and 0.565 at depth 50. The refusal limits and the ranks of the planted sentences were not known yet.
- **2026-12-28, after the other runs (build issue 4):** the limits follow from the rule above and are in
  [the table](#the-frozen-reranker-and-refusal-limits), with all digits. The limit of row A is the 14.13 of the pilot. The
  command `refusal` allows a difference of 0.001 when it works them out again, because another processor may change the last
  digits of a score. The system itself uses the frozen numbers. A second run of all five rows gave the same run files, digit
  by digit.
- **2026-12-28, made exact (build issue 4):** the source check is in `corpus.load`, the one place where files turn into
  sentences, so every row has it. An added file brings sentences and never claims. It may not reuse the id of a sentence that
  is there.
- **2026-12-28, open:** the acceptance criterion in which a person searches for one claim (10 sentences or "no
  evidence found") has no build issue. The parts exist: `pipeline.search` and `refusal.answer`. The command for a person does not.
