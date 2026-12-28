# ADR 0002: CLIMATE-FEVER sentences, two small models and a CPU for project 2

- **Status:** Accepted (2026-12-28)
- **Date:** 2026-12-28

## Context

Project 2 compares hybrid search with BM25. It needs a corpus on climate, materials or chemistry with relevance labels made
by people. It must run on a laptop with 7.9 GB of memory, about 5 GB of it free, and no GPU.

Three things in ecosys [ADR 0004](https://github.com/nghiep-pham-ecosys/ecosys/blob/main/docs/adr/0004-ai-engineering-lab.md)
apply. Only CC0, CC BY and CC BY-SA files may be committed. Local models are named as bge-m3 and bge-reranker-v2-m3. Project 2
uses pgvector.

All pages below were read on 2026-12-28.

### Corpus candidates

| | [CLIMATE-FEVER](https://github.com/tdiggelm/climate-fever-dataset) | [BRIGHT](https://huggingface.co/datasets/xlangai/BRIGHT), earth science and sustainable living | [ChemRxivRetrieval](https://huggingface.co/datasets/BASF-AI/ChemRxivRetrieval) |
|---|---|---|---|
| Queries | 1,535 real climate claims | 116 and 108 questions from Stack Exchange | 5,000 |
| Texts | 5,240 judged Wikipedia sentences | 121,249 and 60,792 passages from web pages | 69,457 paragraphs from chemistry papers |
| Who made the labels | people, at least 2 votes per pair | people, reviewed | nobody: a language model wrote each query from its paragraph |
| Rejected sentences and "no evidence" cases | yes: 474 claims have no supporting or refuting sentence | not in the labels | no |
| Licence of the labels | none stated in the repository; "unknown" on its [dataset page](https://huggingface.co/datasets/tdiggelm/climate_fever). The [BEIR copy](https://huggingface.co/datasets/BeIR/climate-fever) says CC BY-SA 4.0 | CC BY 4.0 | CC BY-NC 4.0 |
| Licence of the texts | [Wikipedia](https://en.wikipedia.org/wiki/Wikipedia:Copyrights): CC BY-SA 4.0 | web pages of many owners; their licences are not listed on the page | the page says CC BY-NC-SA 4.0 |

[ClimRetrieve](https://github.com/tobischimanski/ClimRetrieve) was also read. Its labels come from experts, but it has 16 core
questions, texts from company reports and no licence in the repository.

## Decision

1. **Corpus: CLIMATE-FEVER.** It is the only candidate on climate with labels by people, rejected sentences and enough
   queries for a separate tuning set.
2. **Fetch, never commit.** The texts could be committed under CC BY-SA. The claims and labels could not, because their own
   source states no licence, and we do not rely on the label of a copy. A script fetches the original file at a pinned
   commit and checks its SHA-256. The repo holds claim ids, sentence ids and our scores.
3. **Models: `bge-small-en-v1.5` (MIT) and `ms-marco-MiniLM-L6-v2` (Apache 2.0),** at pinned revisions, in ONNX format. They
   replace the two models of ADR 0004 for this project.

   | Model | Weights | Measured peak memory |
   |---|---|---|
   | [bge-m3](https://huggingface.co/BAAI/bge-m3) | 2,271 MB | not run |
   | [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | 2,271 MB | not run |
   | [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | 133 MB | 516 MB |
   | [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | 91 MB | 412 MB, in batches of 10 |

   The large pair needs 4.5 GB for the weights alone, which leaves nothing for the rest of the machine. One at a time might
   fit, but we did not test it. The corpus is English, so the many languages of bge-m3 are not needed.
4. **Exact vector search for the evaluation, pgvector as a store.** With 5,240 vectors, an exact scan is fast and leaves no
   index setting to tune. pgvector must return the same top 10.
5. **Dependencies: `core/` stays stdlib only, and a project may have its own.**
   - A project lists them in `projects/NN-<slug>/requirements.in`, with an exact, hashed `requirements.txt` made by
     [`uv pip compile`](https://docs.astral.sh/uv/pip/compile/).
   - Each one needs a reason and an open licence in the project's ADR. Models load from safe formats (ONNX or safetensors),
     never from pickle files.
   - `just ci` installs none of them. Metrics, fusion and the bootstrap are stdlib code, so CI can test them and recompute the
     results from run files.
   - Project 2 needs four: `numpy` (BSD-3-Clause and others), `onnxruntime` (MIT), `tokenizers` (Apache 2.0) and
     `snowballstemmer` (BSD-3-Clause). A Postgres driver is chosen in build issue 3. PyTorch is not needed.
   - 2026-12-28, build issue 2: `requirements.txt` holds `snowballstemmer` 3.2.1, the first of the four. The tests of row A
     need it, so the CI workflow installs that file with `--require-hashes`. `just ci` still installs nothing: without the
     package, those tests fail and name the install command. Build issue 3 decides if CI also installs the packages it adds.
   - 2026-12-28, build issue 3: **CI installs the whole file.** The tests then run the real `tokenizers` and `numpy`, so they fix
     the prefix, the longest input and the order of ties, and they break when an update changes an interface. It is still
     one file and one command. The price is about 200 MB of installed packages. CI gets no model, dataset or database.
   - The Postgres driver is `psycopg` 3.3.11 (LGPL-3.0-only). It is the usual driver for Postgres, and its binary package needs
     no compiler. The package is installed unchanged and no file of it is in this repo. Vectors go in as text, so the
     `pgvector` Python package is not needed.
   - `tokenizers` brings `huggingface-hub` and its HTTP packages along. Nothing here uses them: the models are fetched with the
     standard library. All of them have open licences (MIT, BSD, Apache 2.0, and MPL 2.0 with MIT for `tqdm`).
   - 2026-12-28, build issue 4: no new package. PyYAML 6.0.1 (MIT) was in the file already, as a dependency of
     `huggingface-hub`. Now the source check reads `data/manifest.yaml` with it, so row A needs it too.
   - pgvector itself has the PostgreSQL licence. The image is pinned by digest in `infra/pgvector/compose.yaml`.

## Consequences

- The corpus is small and made only of sentences that someone judged for some claim. Search is easier here than in all of
  Wikipedia. Only the differences between systems carry meaning.
- The dataset authors picked the 5 candidates per claim with a sentence-embedding model and a neural reranker, after BM25 had
  picked the articles ([paper](https://arxiv.org/abs/2012.00614), section 2.2). This can favour vectors. The evaluation plan
  has a guard and a hand check for it.
- The labels are noisy: the authors report an agreement of 0.334 (Krippendorff's alpha).
- A result with small models says nothing about bge-m3. If the hybrid fails, "small models fail here" is the honest claim.
- If the dataset repository goes away, a fresh clone cannot repeat the run. CI can still recompute the numbers from the run
  files.

## Options rejected

- **BRIGHT:** good labels and a clear licence for them. But its questions are built to need reasoning, the two topics are only
  partly about climate, 224 queries leave little for tuning, and the corpus is 35 times larger. It is a fair second test later.
- **ChemRxivRetrieval:** a query written by a model from one paragraph is weak evidence of what a person needs, and the licence
  is non-commercial.
- **CLIMATE-FEVER in BEIR:** the same claims over 5.4 million Wikipedia articles. At the measured speed, embedding them would
  take about a day on this machine even if each were as short as our sentences.
- **Labels made by a language model:** weak evidence, and not needed here.
- **sentence-transformers with PyTorch:** easier code, but a much larger install for two small models.
- **One dependency list for the whole repo:** every project would carry the packages of all others.
