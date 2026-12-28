"""Row A: BM25 keyword search with the frozen settings of row_a.py. It needs one package, pinned in
requirements.txt: snowballstemmer.

`python3 -m projects.02-hybrid-search.bm25 OUT` searches every claim of the tuning set and writes a run file, in the
format of eval/README.md. The final set is refused: build issue 5 scores it once, for all rows together.
"""

import argparse
import datetime
import importlib.metadata
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from functools import lru_cache
from pathlib import Path

from data import climate_fever

from . import corpus as corpus_module
from . import row_a
from .corpus import Corpus, Sentence

ROOT = Path(__file__).resolve().parents[2]
_TOKEN = re.compile(f"[{row_a.TOKEN_CHARACTERS}]+")
_REWRITE = re.compile(
    f"(?<![{row_a.TOKEN_CHARACTERS}])({'|'.join(map(re.escape, row_a.REWRITES))})(?![{row_a.TOKEN_CHARACTERS}])"
)
INSTALL = "python3 -m pip install --require-hashes -r projects/02-hybrid-search/requirements.txt"


class RunRefused(Exception):
    """This run is not allowed, or its commit cannot be named."""


class StemmerError(Exception):
    """The pinned stemmer is missing, or another version is installed."""


@lru_cache(maxsize=None)
def _stemmer() -> Callable[[str], str]:
    """The stemmer of the pinned package. Another version gives other stems, so it would be another baseline."""
    try:
        version = importlib.metadata.version("snowballstemmer")
    except importlib.metadata.PackageNotFoundError:
        version = None
    if version != row_a.STEMMER_VERSION:
        found = f"{version} is installed" if version else "it is not installed"
        raise StemmerError(f"row A needs snowballstemmer {row_a.STEMMER_VERSION}, but {found}. Run: {INSTALL}")
    # Not snowballstemmer.stemmer("english"): that function can hand over to another package, PyStemmer.
    from snowballstemmer.english_stemmer import EnglishStemmer

    return lru_cache(maxsize=None)(EnglishStemmer().stemWord)  # the corpus repeats its words


def tokens(text: str) -> list[str]:
    """Lower case, the CO2 rewrite, runs of a-z0-9, stop words out, then the stemmer."""
    text = _REWRITE.sub(lambda match: row_a.REWRITES[match[0]], text.lower())
    stem = _stemmer()
    return [stem(word) for word in _TOKEN.findall(text) if word not in row_a.STOP_WORDS]


class Index:
    """BM25 over sentences. A sentence without tokens is never found, but counts in N and in the average length."""

    def __init__(self, sentences: Iterable[Sentence]) -> None:
        lengths: dict[str, int] = {}
        counts: defaultdict[str, dict[str, int]] = defaultdict(dict)  # token -> sentence id -> times
        for sentence in sentences:
            words = tokens(row_a.TEXT.format(article=sentence.article, sentence=sentence.text))
            lengths[sentence.id] = len(words)
            for word, times in Counter(words).items():
                counts[word][sentence.id] = times
        n = len(lengths)
        average = sum(lengths.values()) / n if n else 0.0
        self._weights: dict[str, dict[str, float]] = {}  # token -> sentence id -> its part of the score
        for word, found in counts.items():
            idf = math.log(1 + (n - len(found) + 0.5) / (len(found) + 0.5))
            self._weights[word] = {
                s: idf * tf * (row_a.K1 + 1) / (tf + row_a.K1 * (1 - row_a.B + row_a.B * lengths[s] / average))
                for s, tf in found.items()
            }

    def search(self, query: str, depth: int = row_a.DEPTH) -> list[tuple[str, float]]:
        """The best `depth` sentence ids with their scores; equal scores by sentence id.

        A word that is in the query twice counts twice. A sentence that shares no token with the query is left out.
        """
        scores: defaultdict[str, float] = defaultdict(float)
        for word, times in Counter(tokens(query)).items():
            for sentence, weight in self._weights.get(word, {}).items():
                scores[sentence] += times * weight
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:depth]


def refuse_final(set_name: str) -> None:
    if set_name != "tuning":
        raise RunRefused(
            f"no search on the {set_name} set: build issue 5 scores the final set once, for all rows together (spec.md)"
        )


def run_lines(corpus: Corpus, set_name: str, date: str, commit: str) -> Iterator[str]:
    """The lines of the run file. They hold ids and scores, never text or a label."""
    refuse_final(set_name)
    index = Index(corpus.sentences.values())
    yield json.dumps(
        {
            "row": row_a.ROW,
            "set": set_name,
            "date": date,
            "commit": commit,
            "dataset_sha256": climate_fever.CLIMATE_FEVER.sha256,
            "models": {},
            "depth": row_a.DEPTH,
        }
    )
    for claim in corpus.claims_in(set_name):
        yield json.dumps({"claim_id": claim.id, "results": index.search(claim.text)})


def current_commit(root: Path = ROOT) -> str:
    """The commit of the code. Refused if the code has changes that are not committed, so the run file cannot lie."""

    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError) as error:
            raise RunRefused(f"cannot name the commit of the code: {error}") from None

    if git("status", "--porcelain", "--", "data", "projects/02-hybrid-search"):
        raise RunRefused("commit the changes in data/ and projects/02-hybrid-search/ first: a run names its commit")
    return git("rev-parse", "HEAD").strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m projects.02-hybrid-search.bm25", description="Write a run file.")
    parser.add_argument("out", type=Path, help="the run file to write")
    parser.add_argument("--set", default="tuning", choices=tuple(corpus_module.SPLIT), help="final is refused")
    args = parser.parse_args(argv)
    try:
        refuse_final(args.set)  # before anything is read
        _stemmer()
        commit = current_commit()
        lines = list(run_lines(corpus_module.load(), args.set, datetime.date.today().isoformat(), commit))
        args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except (RunRefused, StemmerError, OSError, climate_fever.DatasetError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"row {row_a.ROW}, {args.set} set: {len(lines) - 1} claims written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
