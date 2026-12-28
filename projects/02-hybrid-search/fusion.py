"""Row C: reciprocal rank fusion of rows A and B, with the frozen constant of row_c.py. Stdlib only, no model.

`python3 -m projects.02-hybrid-search.fusion RUN_A RUN_B OUT` joins two run files into a third.
`python3 -m projects.02-hybrid-search.fusion RUN_A RUN_B --grid` scores every constant that the spec allows.
"""

import argparse
import datetime
import sys
import tempfile
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path

from data import climate_fever

from . import corpus as corpus_module
from . import row_a, row_b, row_c, runs
from .bm25 import RunRefused, current_commit, refuse_final
from .score import Run, RunFileError, read_run, report


def fuse(lists: Sequence[Sequence[str]], constant: int, depth: int = row_c.DEPTH) -> list[tuple[str, float]]:
    """The best `depth` ids: each list adds 1 / (constant + rank), ranks from 1. Equal scores go by sentence id.

    A sentence that is not in a list gets nothing from it.
    """
    scores: defaultdict[str, float] = defaultdict(float)
    for ranked in lists:
        for rank, sentence in enumerate(ranked, 1):
            scores[sentence] += 1 / (constant + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:depth]


def check_inputs(a: Run, b: Run, commit: str) -> None:
    """The two runs must be rows A and B of the tuning set, from the code of this commit."""
    for run, row in ((a, row_a), (b, row_b)):
        refuse_final(run.set)
        if (run.row, run.depth) != (row.ROW, row.DEPTH):
            raise RunRefused(f"expected row {row.ROW} with depth {row.DEPTH}, got row {run.row} with depth {run.depth}")
        if run.commit != commit:
            raise RunRefused(f"row {run.row} was made by the code of another commit: {run.commit}; make it again")
    if a.results.keys() != b.results.keys():
        raise RunRefused("the two runs do not have the same claims")


def run_lines(a: Run, b: Run, constant: int, date: str, commit: str) -> Iterator[str]:
    """The lines of the run file."""
    check_inputs(a, b, commit)
    results = ((claim, fuse([a.results[claim], b.results[claim]], constant)) for claim in a.results)
    yield from runs.lines(row_c.ROW, a.set, date, commit, b.models, row_c.DEPTH, results)


def grid_report(a: Run, b: Run, date: str, commit: str) -> str:
    """The scores of every constant of the grid, and the gain of each over row A."""
    out = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "c.jsonl"
        for constant in row_c.GRID:
            path.write_text("\n".join(run_lines(a, b, constant, date, commit)) + "\n", encoding="utf-8")
            out.append(f"constant {constant}: {report(read_run(path), a, corpus_module.load())}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m projects.02-hybrid-search.fusion", description="Join two run files.")
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("out", type=Path, nargs="?", help="the run file to write, with the frozen constant")
    what.add_argument("--grid", action="store_true", help="score every constant and write no file")
    args = parser.parse_args(argv)
    try:
        commit, date = current_commit(), datetime.date.today().isoformat()
        a, b = read_run(args.run_a), read_run(args.run_b)
        if args.grid:
            print(grid_report(a, b, date, commit))
            return 0
        lines = list(run_lines(a, b, row_c.CONSTANT, date, commit))
        args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except (RunRefused, RunFileError, OSError, climate_fever.DatasetError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"row {row_c.ROW}, {a.set} set, constant {row_c.CONSTANT}: {len(lines) - 1} claims written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
