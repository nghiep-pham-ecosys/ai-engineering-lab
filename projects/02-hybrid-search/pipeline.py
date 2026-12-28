"""Rows A to E for single texts: the off-topic questions and the claims of the poisoned-document test.

It calls the functions that write the run files, with the same settings. A text gets the results that a claim would get.
"""

from collections.abc import Mapping

from . import bm25, row_c, row_d, row_e, vectors
from .corpus import Sentence
from .cross_encoder import CrossEncoder
from .embedding import Embedder
from .fusion import fuse
from .rerank import rerank

Results = list[tuple[str, float]]


def search(
    text: str,
    sentences: Mapping[str, Sentence],
    keywords: bm25.Index,
    index: vectors.Index,
    embedder: Embedder,
    model: CrossEncoder,
) -> dict[str, Results]:
    """The results of each row for one text."""
    found = {"A": keywords.search(text), "B": index.search(embedder.claim(text))}
    found["C"] = fuse([[s for s, _ in found[row]] for row in "AB"], row_c.CONSTANT)
    for row in (row_d, row_e):
        found[row.ROW] = rerank(text, [s for s, _ in found[row.INPUT]], sentences, model, row.DEPTH)
    return found
