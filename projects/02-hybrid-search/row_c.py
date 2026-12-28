"""The frozen settings of row C, rank fusion of rows A and B. This is the only place that holds them.

The spec allows two constants and no other choice. `python3 -m projects.02-hybrid-search.fusion A B --grid` scores both.
"""

from . import row_a

ROW = "C"
GRID = (10, 60)
CONSTANT = 60  # the default of the spec, until the grid has run
DEPTH = row_a.DEPTH  # results per claim that are read from each list, and that are written
