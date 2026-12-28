"""Rows D and E: the reranker on the first results of rows C and A, with the frozen settings of row_d.py and row_e.py.

`python3 -m projects.02-hybrid-search.rerank RUN_C OUT` writes row D, and `rerank RUN_A OUT` writes row E.
With `--depth 50`, `rerank RUN_C RUN_D --grid RUN_A` then scores every depth that the spec allows, from the scores that are
in RUN_D. No model runs, so each pair is scored once.
"""

import argparse
import datetime
import json
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from data import climate_fever

from . import corpus as corpus_module
from . import row_a, row_c, row_d, row_e, runs
from .bm25 import RunRefused, current_commit, refuse_final
from .corpus import Corpus, Sentence
from .cross_encoder import CrossEncoder
from .embedding import ModelError
from .score import Run, RunFileError, read_run, report

ROWS = {row.INPUT: row for row in (row_d, row_e)}  # the row that is read -> the settings of the row that is made
DEPTHS = {row_a.ROW: row_a.DEPTH, row_c.ROW: row_c.DEPTH}  # of the rows that are read


def order(scores: Mapping[str, float]) -> list[tuple[str, float]]:
    """From high to low score; equal scores by sentence id."""
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def rerank(
    claim: str, ranked: Sequence[str], sentences: Mapping[str, Sentence], model: CrossEncoder, depth: int = row_d.DEPTH
) -> list[tuple[str, float]]:
    """The first `depth` ids of `ranked`, in the order of the reranker. Later ids are dropped."""
    first = ranked[:depth]
    texts = [row_d.TEXT.format(article=sentences[s].article, sentence=sentences[s].text) for s in first]
    return order(dict(zip(first, model.scores(claim, texts), strict=True)))


def check_input(run: Run, commit: str) -> None:
    """The run must be row A or C of the tuning set, from the code of this commit."""
    refuse_final(run.set)
    if run.row not in ROWS:
        raise RunRefused(f"expected row {' or '.join(sorted(ROWS))}, got row {run.row}")
    if run.depth != DEPTHS[run.row]:
        raise RunRefused(f"expected row {run.row} with depth {DEPTHS[run.row]}, got depth {run.depth}")
    if run.commit != commit:
        raise RunRefused(f"row {run.row} was made by the code of another commit: {run.commit}; make it again")


def run_lines(
    run: Run, corpus: Corpus, date: str, commit: str, model: CrossEncoder, depth: int = row_d.DEPTH
) -> Iterator[str]:
    """The lines of the run file. They hold ids and scores, never text or a label."""
    check_input(run, commit)
    row = ROWS[run.row]
    claims = corpus.claims_in(run.set)
    if run.results.keys() != {c.id for c in claims}:
        raise RunRefused(f"row {run.row} does not have the claims of the {run.set} set")
    results = ((c.id, rerank(c.text, run.results[c.id], corpus.sentences, model, depth)) for c in claims)
    yield from runs.lines(row.ROW, run.set, date, commit, run.models | {row_d.MODEL: row_d.REVISION}, depth, results)


def read_scores(path: Path) -> dict[str, list[tuple[str, float]]]:
    """Claim id -> pairs of sentence id and score, from a run file that `read_run` has checked."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return {row["claim_id"]: [(s, value) for s, value in row["results"]] for row in map(json.loads, lines[1:])}


def grid_report(ranked: Run, reranked_path: Path, baseline: Run) -> str:
    """The scores of every depth of the grid, and the gain of each over the baseline and over the input row."""
    reranked = read_run(reranked_path)
    for run in (ranked, reranked, baseline):
        refuse_final(run.set)
    if (ranked.row, reranked.row, baseline.row) != (row_d.INPUT, row_d.ROW, row_a.ROW):
        raise RunRefused(f"the grid needs rows {row_d.INPUT}, {row_d.ROW} and {row_a.ROW}, in this order")
    if len({ranked.commit, reranked.commit, baseline.commit}) != 1:
        raise RunRefused("the three runs were made by the code of different commits")
    if reranked.depth != max(row_d.GRID):
        raise RunRefused(f"the grid needs row {row_d.ROW} with depth {max(row_d.GRID)}, got depth {reranked.depth}")
    scores = {claim: dict(found) for claim, found in read_scores(reranked_path).items()}
    if {claim: set(found) for claim, found in scores.items()} != {c: set(r) for c, r in ranked.results.items()}:
        raise RunRefused(f"row {row_d.ROW} was not made from this row {row_d.INPUT}")
    corpus = corpus_module.load()
    out = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "d.jsonl"
        for depth in row_d.GRID:
            results = ((c, order({s: scores[c][s] for s in found[:depth]})) for c, found in ranked.results.items())
            text = runs.lines(
                row_d.ROW, reranked.set, reranked.date, reranked.commit, reranked.models, depth, results
            )
            path.write_text("\n".join(text) + "\n", encoding="utf-8")
            run = read_run(path)
            gain = report(run, ranked, corpus).split("\n", 3)[3]
            out.append(f"depth {depth}: {report(run, baseline, corpus)}\n{gain}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m projects.02-hybrid-search.rerank", description="Rerank a run file.")
    parser.add_argument("run", type=Path, help="row C, to make row D; or row A, to make row E")
    parser.add_argument("out", type=Path, help="the run file to write; with --grid, the row D to read")
    parser.add_argument("--depth", type=int, default=row_d.DEPTH, choices=row_d.GRID, help="the default is the frozen one")
    parser.add_argument("--grid", type=Path, metavar="RUN_A", help="score every depth from row D and write no file")
    args = parser.parse_args(argv)
    try:
        run = read_run(args.run)
        refuse_final(run.set)  # before anything else is read
        if args.grid:
            print(grid_report(run, args.out, read_run(args.grid)))
            return 0
        commit, date = current_commit(), datetime.date.today().isoformat()
        check_input(run, commit)
        corpus, model = corpus_module.load(), CrossEncoder.load()
        lines = list(run_lines(run, corpus, date, commit, model, args.depth))
        args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except (RunRefused, RunFileError, ModelError, OSError, climate_fever.DatasetError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    row = ROWS[run.row]
    print(f"{model.pairs} pairs scored; cut at {row_d.MAX_TOKENS} tokens: {model.cut}")
    print(f"row {row.ROW}, {run.set} set, depth {args.depth}: {len(lines) - 1} claims written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
