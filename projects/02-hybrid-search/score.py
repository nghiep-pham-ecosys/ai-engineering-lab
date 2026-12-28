"""Read run files, check them and score them. The format is in eval/README.md (Run files).

`python3 -m projects.02-hybrid-search.score RUN [BASELINE]` prints the scores of RUN and its gain over BASELINE.
"""

import argparse
import datetime
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from data import climate_fever

from . import corpus as corpus_module
from .corpus import Corpus
from .metrics import Estimate, bootstrap_mean, ndcg_at, paired_gain, recall_at

K = 10
ROWS = ("A", "B", "C", "D", "E")
METADATA = {"row", "set", "date", "commit", "dataset_sha256", "models", "depth"}


class RunFileError(ValueError):
    """The file does not follow the format, or does not fit the dataset."""


@dataclass(frozen=True)
class Run:
    row: str
    set: str
    date: str
    commit: str
    dataset_sha256: str
    models: dict[str, str]
    depth: int
    results: dict[str, list[str]] = field(repr=False)  # claim id -> sentence ids, best first


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RunFileError(message)


def _is_date(value: object) -> bool:
    try:
        return isinstance(value, str) and datetime.date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _check_metadata(meta: object) -> None:
    _require(
        isinstance(meta, dict) and meta.keys() == METADATA, f"the metadata must have the fields {sorted(METADATA)}"
    )
    _require(meta["row"] in ROWS, f"row must be one of {ROWS}")
    _require(meta["set"] in tuple(corpus_module.SPLIT), "set must be tuning or final")
    _require(_is_date(meta["date"]), "date must look like 2026-12-28")
    _require(
        isinstance(meta["commit"], str) and bool(re.fullmatch(r"[0-9a-f]{40}", meta["commit"])),
        "commit must be 40 hex digits",
    )
    _require(meta["dataset_sha256"] == climate_fever.CLIMATE_FEVER.sha256, "dataset_sha256 is not the pinned dataset")
    models = meta["models"]
    _require(
        isinstance(models, dict) and all(isinstance(v, str) and v for v in models.values()),
        "models must map names to revisions",
    )
    _require(bool(models) == (meta["row"] != "A"), "rows B to E name their models, row A has none")
    _require(type(meta["depth"]) is int and meta["depth"] >= K, f"depth must be a whole number of at least {K}")


def _check_results(results: object, depth: int) -> list[str]:
    _require(isinstance(results, list) and len(results) <= depth, f"results must be a list of at most {depth} pairs")
    for pair in results:
        _require(
            isinstance(pair, list)
            and len(pair) == 2
            and isinstance(pair[0], str)
            and type(pair[1]) in (int, float)
            and math.isfinite(pair[1]),
            "a result must be a pair of a sentence id and a finite score",
        )
    ids = [sentence for sentence, _ in results]
    _require(len(set(ids)) == len(ids), "a sentence is in the results twice")
    order = sorted(results, key=lambda pair: (-pair[1], pair[0]))
    _require(results == order, "results must go from high to low score, and equal scores by sentence id")
    return ids


def read_run(path: Path) -> Run:
    """The run in `path`, checked as far as that is possible without the dataset."""
    lines = path.read_text(encoding="utf-8").splitlines()
    results: dict[str, list[str]] = {}
    meta: dict = {}
    _require(bool(lines), f"{path} is empty")
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            if number == 1:
                _check_metadata(row)
                meta = row
                continue
            _require(
                isinstance(row, dict) and row.keys() == {"claim_id", "results"},
                "a claim must have claim_id and results",
            )
            _require(isinstance(row["claim_id"], str), "claim_id must be text")
            _require(row["claim_id"] not in results, "the claim is there twice")
            results[row["claim_id"]] = _check_results(row["results"], meta["depth"])
        except ValueError as error:  # also a line that is not JSON
            raise RunFileError(f"{path}, line {number}: {error}") from None
    return Run(**meta, results=results)


def claim_scores(run: Run, corpus: Corpus) -> dict[str, dict[str, float]]:
    """Per metric, the score of each claim with evidence. The other claims are left out, never counted as 0 or 1."""
    claims = corpus.claims_in(run.set)
    missing = len({c.id for c in claims} - run.results.keys())
    extra = len(run.results.keys() - {c.id for c in claims})
    _require(
        not missing and not extra,
        f"row {run.row}: {missing} claims of the {run.set} set are missing, {extra} do not belong to it",
    )
    unknown = {s for ids in run.results.values() for s in ids} - corpus.sentences.keys()
    _require(not unknown, f"row {run.row}: {len(unknown)} sentence ids are not in the corpus")
    scored = [c for c in claims if c.relevant]
    return {
        f"recall@{K}": {c.id: recall_at(K, run.results[c.id], c.relevant) for c in scored},
        f"nDCG@{K}": {c.id: ndcg_at(K, run.results[c.id], c.relevant) for c in scored},
    }


def _line(label: str, estimate: Estimate, sign: str = "") -> str:
    return (
        f"  {label:<10} {estimate.mean:{sign}.3f}  95% interval {estimate.low:{sign}.3f} to {estimate.high:{sign}.3f}"
    )


def report(run: Run, baseline: Run | None, corpus: Corpus) -> str:
    _require(baseline is None or baseline.set == run.set, "the two runs are not on the same set")
    scores = claim_scores(run, corpus)
    scored = len(scores[f"recall@{K}"])
    lines = [
        f"row {run.row}, {run.set} set: {scored} claims scored, {len(run.results) - scored} without evidence left out"
    ]
    lines += [_line(name, bootstrap_mean([values[c] for c in sorted(values)])) for name, values in scores.items()]
    if baseline:
        other = claim_scores(baseline, corpus)
        lines.append(f"gain of row {run.row} over row {baseline.row}, paired by claim")
        lines += [_line(name, paired_gain(values, other[name]), "+") for name, values in scores.items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m projects.02-hybrid-search.score", description="Score a run file.")
    parser.add_argument("run", type=Path)
    parser.add_argument("baseline", type=Path, nargs="?")
    args = parser.parse_args(argv)
    try:
        run = read_run(args.run)
        baseline = read_run(args.baseline) if args.baseline else None
        print(report(run, baseline, corpus_module.load()))
    except (RunFileError, OSError, climate_fever.DatasetError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
