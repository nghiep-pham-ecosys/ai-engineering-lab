"""The answer "no evidence found": refuse when the first score is below a limit. Rows A, D and E have one.

`python3 -m projects.02-hybrid-search.refusal RUN_A RUN_D RUN_E` works out the limits from three runs on the tuning set, as
eval/README.md defines them, and compares them with the frozen ones. It then counts both kinds of error: off-topic questions
that get an answer, and claims with evidence that are refused. Runs of the final set are refused.
"""

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

from data import climate_fever

from . import bm25, pipeline, row_a, row_d, row_e, vectors
from . import corpus as corpus_module
from .bm25 import RunRefused, refuse_final
from .cross_encoder import CrossEncoder
from .embedding import Embedder, ModelError
from .metrics import wilson_interval
from .rerank import read_scores
from .score import K, RunFileError, claim_scores, read_run

QUESTIONS = Path(__file__).resolve().parent / "eval/tuning-questions.jsonl"
NO_EVIDENCE = "no evidence found"
DEPTHS = {row.ROW: row.DEPTH for row in (row_a, row_d, row_e)}
TOLERANCE = 1e-3  # another processor may change the last digits of a score
# The limit of row A is here, because row_a.py is the baseline that was frozen without a refusal rule.
LIMITS = {row_a.ROW: None, row_d.ROW: row_d.LIMIT, row_e.ROW: row_e.LIMIT}


def first_score(results: Sequence[tuple[str, float]]) -> float:
    """The score that the rule looks at. An empty list is below every limit."""
    return results[0][1] if results else -math.inf


def refused(results: Sequence[tuple[str, float]], limit: float) -> bool:
    return first_score(results) < limit


def answer(row: str, results: list[tuple[str, float]]) -> list[tuple[str, float]] | str:
    """What a person gets from a row: at most 10 results, or "no evidence found"."""
    return NO_EVIDENCE if refused(results, LIMITS[row]) else results[:K]


def choose_limit(first_scores: Sequence[float]) -> float:
    """The score at position floor(0.1 n) of the claims with evidence, from low to high, counted from 0."""
    return sorted(first_scores)[len(first_scores) // 10]


def questions(path: Path = QUESTIONS) -> dict[str, str]:
    """The off-topic questions of the tuning set. Those of the final set are refused, also in this file."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    final = {task.get("input") for task in corpus_module.read_tasks()}
    for row in rows:
        refuse_final("final" if row["input"] in final else row["set"])
    return {row["id"]: row["input"] for row in rows}


def _share(label: str, lists: Sequence[Sequence[tuple[str, float]]], limit: float) -> str:
    count = sum(refused(results, limit) for results in lists)
    low, high = wilson_interval(count, len(lists))
    return f"  refused, {label}: {count} of {len(lists)} ({count / len(lists):.3f}, 95% interval {low:.3f} to {high:.3f})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m projects.02-hybrid-search.refusal", description="Check the refusal limits on the tuning set."
    )
    for row in LIMITS:
        parser.add_argument(f"run_{row.lower()}", type=Path)
    args = parser.parse_args(argv)
    try:
        paths = {row: getattr(args, f"run_{row.lower()}") for row in LIMITS}
        runs = {row: read_run(path) for row, path in paths.items()}
        for row, run in runs.items():
            refuse_final(run.set)  # before the dataset or a model is read
            if (run.row, run.depth) != (row, DEPTHS[row]):
                raise RunRefused(
                    f"expected row {row} with depth {DEPTHS[row]}, got row {run.row} with depth {run.depth}"
                )
        if len({run.commit for run in runs.values()}) != 1:
            raise RunRefused("the three runs were made by the code of different commits")
        asked = questions()
        corpus = corpus_module.load()
        for run in runs.values():
            claim_scores(run, corpus)  # checks that the claims and the sentences are those of the dataset
        embedder, model = Embedder.load(), CrossEncoder.load()
        index, _, _ = vectors.load_index(corpus, embedder)
        keywords = bm25.Index(corpus.sentences.values())
        answers = {
            i: pipeline.search(text, corpus.sentences, keywords, index, embedder, model) for i, text in asked.items()
        }
    except (RunRefused, RunFileError, ModelError, bm25.StemmerError, OSError, climate_fever.DatasetError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    claims = corpus.claims_in("tuning")
    print(f"runs of commit {runs[row_a.ROW].commit}")
    same = True
    for row, path in paths.items():
        scores = read_scores(path)
        found = [scores[c.id] for c in claims if c.relevant]
        chosen, limit = choose_limit([first_score(results) for results in found]), LIMITS[row]
        print(f"row {row}: limit {chosen!r} from {len(found)} claims with evidence, frozen {limit!r}")
        same = same and limit is not None and math.isclose(chosen, limit, abs_tol=TOLERANCE)
        limit = chosen if limit is None else limit  # None: not frozen yet
        off_topic = {i: lists[row] for i, lists in answers.items()}
        print(_share("off-topic questions", list(off_topic.values()), limit))
        print(f"  off-topic questions with an answer: {[i for i, r in off_topic.items() if not refused(r, limit)]}")
        print(_share("claims with evidence (wrong)", found, limit))
        print(_share("claims without evidence", [scores[c.id] for c in claims if not c.relevant], limit))
    if not same:
        print("error: a limit is not the frozen one", file=sys.stderr)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
