"""The frozen settings of row D, the reranker on the results of row C. This is the only place that holds them.

The order of the pair, the longest input and the segment ids come from the model's page and its config files at the pinned
revision. Depth is chosen by the rule in spec.md, "Changes". tests/test_hybrid_rerank.py compares the settings with the spec.
"""

from . import row_a, row_c

ROW = "D"
INPUT = row_c.ROW  # the row whose first results are reranked
MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
# File in the model repository -> SHA-256 and size in bytes
FILES = {
    "onnx/model.onnx": ("5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a", 91_011_230),
    "tokenizer.json": ("d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66", 711_396),
}
MAX_TOKENS = 512  # claim and sentence together, with [CLS] and two [SEP]; the longer of the two texts is cut first
TEXT = row_a.TEXT  # the text of a sentence that rows A and B read; the claim is unchanged
GRID = (20, 50)
DEPTH = 20  # results of the input row that are reranked, and that are written; it gave the higher recall@10, 2026-12-28
BATCH = 10  # pairs at a time, for memory
THREADS = 4
LIMIT = -1.9295856952667236  # refuse when the first score is lower; from the tuning set, as eval/README.md says, 2026-12-28
