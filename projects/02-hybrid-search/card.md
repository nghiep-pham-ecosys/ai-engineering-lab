# Model and prompt card

State on 2026-12-28: both models are in use. No final result yet.

| Item | Value |
|---|---|
| Models | embedding: [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5), revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, MIT, 384 numbers per text. Reranker: [`cross-encoder/ms-marco-MiniLM-L6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`, Apache 2.0. Both run locally. Pages read 2026-12-28 |
| Prompts | none: no chat model is used |
| Data | CLIMATE-FEVER at commit `03de616`, fetched at run time. Its row is in `data/manifest.yaml` |
| Intended use | learning, and finding candidate sentences for a person who checks a climate claim in English |
| Out of scope | a verdict on a claim, medical or legal use, other languages, search over all of Wikipedia |
| Evaluation | planned in [`spec.md`](spec.md#evaluation-plan). Tuning scores of the [embedding model](spec.md#the-frozen-vectors-and-fusion) and the [reranker](spec.md#the-frozen-reranker-and-refusal-limits) exist; the final set was not run |
| Known failures | measured on the tuning set: about 3 of 4 claims without evidence still get an answer, and a planted sentence that copies its claim ranks first with both models. Only the source check stops it. Expected: labels that favour vector search and neural rerankers |
| Training data | reranker: MS MARCO passages, per its page. Embedding model: the page gives no complete list for English, so an overlap with this dataset cannot be ruled out |
| Data terms of each provider | no provider: both models run on the local machine and no text leaves it |
