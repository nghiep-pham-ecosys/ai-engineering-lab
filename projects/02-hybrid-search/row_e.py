"""The frozen settings of row E, the reranker on the results of row A. All but its input are those of row D.

So the difference between rows D and E comes only from the vectors.
"""

from . import row_a, row_d

ROW = "E"
INPUT = row_a.ROW
DEPTH = row_d.DEPTH
