# projects

One folder per project, named `NN-<slug>`, copied from [`_template`](_template/). One project is active at a time, and
its retro comes before the next one starts.

Build order: 2, 4, 3, 6, 1, 7, 8, 5, 9, 10, 11. Nothing is built yet.

| # | Project | Main number at the ship gate |
|---|---|---|
| 2 | [Hybrid search](02-hybrid-search/) (BM25, vectors, reranker): planned, gate G1 | recall@k and nDCG against a BM25-only baseline |
| 4 | Self-correcting RAG that refuses without evidence | correct-refusal rate, faithfulness |
| 3 | GraphRAG on material, process and property | multi-hop accuracy against project 2 |
| 6 | Hand-written MCP server and client, read-only | tool-call contract tests |
| 1 | Context assembler with a token budget | quality at a fixed budget, tokens per task |
| 7 | 3-tier memory with expiry | fact recall, expiry tests |
| 8 | Typed agent team with unit and constraint checks | pass^k, violations caught |
| 5 | Durable workflow with an approval step | resume-after-crash tests, pass^k |
| 9 | Trajectory eval as a local GitHub Action | match against a golden DAG |
| 10 | PII and prompt-injection proxy | mask recall, block rate, false-positive rate |
| 11 | Routing and semantic cache with gCO2 metering | tokens, requests and gCO2 per task, quality delta |
