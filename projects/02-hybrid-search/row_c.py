"""The frozen settings of row C, rank fusion of rows A and B. This is the only place that holds them.

The spec allows two constants and no other choice. `python3 -m projects.02-hybrid-search.fusion A B --grid` scores both.
"""

from . import row_a

ROW = "C"
GRID = (10, 60)
CONSTANT = 10  # the higher recall@10 of row C on the tuning set, 2026-12-28
DEPTH = row_a.DEPTH  # results per claim that are read from each list, and that are written
