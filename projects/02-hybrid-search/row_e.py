"""The frozen settings of row E, the reranker on the results of row A. All but its input are those of row D.

So the difference between rows D and E comes only from the vectors.
"""

from . import row_a, row_d

ROW = "E"
INPUT = row_a.ROW
DEPTH = row_d.DEPTH
LIMIT = -2.6062686443328857  # refuse when the first score is lower; from the tuning set, as eval/README.md says, 2026-12-28
