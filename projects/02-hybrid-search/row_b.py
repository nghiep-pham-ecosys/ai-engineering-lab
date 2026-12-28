"""The frozen settings of row B, vector search. This is the only place that holds them.

The prefix and the longest input come from the model's page and its config files at the pinned revision. So do two steps in
embedding.py: it takes the vector of the first token and scales it to length 1. None of this was tuned.
tests/test_hybrid_vectors.py compares the settings with the table in spec.md, "The frozen vectors and fusion".
"""

from . import row_a

ROW = "B"
MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
# File in the model repository -> SHA-256 and size in bytes
FILES = {
    "onnx/model.onnx": ("828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35", 133_093_490),
    "tokenizer.json": ("d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66", 711_396),
}
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # claims only, never sentences
MAX_TOKENS = 512  # with [CLS], [SEP] and the prefix; the rest of the text is cut
DIMENSIONS = 384
TEXT = row_a.TEXT  # a sentence is embedded with its title, the text that BM25 reads
DEPTH = row_a.DEPTH
BATCH = 8  # sentences at a time, for memory: 32 needs 1.7 GB. Claims go one by one, as in real use
THREADS = 4
