"""The frozen settings of row A, the BM25 baseline. This is the only place that holds them.

They were chosen on the tuning set on 2026-12-28 (spec.md, "The frozen baseline"). tests/test_hybrid_bm25.py compares
them with that table. Do not change a value here: a new value is a new baseline and needs a dated line in the spec.
"""

ROW = "A"
K1 = 0.6
B = 0.5
DEPTH = 50  # results per claim in a run file; fusion and the reranker read the same 50
TEXT = "{article}. {sentence}"

# Applied to the lower-case text, to whole words only: "co 2" inside "taco 2" stays.
REWRITES = {"co2": "carbon dioxide", "co 2": "carbon dioxide"}
TOKEN_CHARACTERS = "a-z0-9"
# Removed after the rewrites and before the stemmer.
STOP_WORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their then there these they this "
    "to was will with".split()
)
STEMMER_VERSION = "3.2.1"  # the English stemmer of the package snowballstemmer; 2.2.0 gives other stems
