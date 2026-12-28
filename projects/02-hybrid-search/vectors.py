"""Row B: exact vector search with the frozen settings of row_b.py.

`python3 -m projects.02-hybrid-search.vectors OUT` searches every claim of the tuning set and writes a run file. The first
run embeds all sentences and keeps the vectors in local/. The final set is refused, as in bm25.py.
"""

import argparse
import datetime
import json
import os
import sys
import tempfile
import zipfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from data import climate_fever

from . import corpus as corpus_module
from . import row_b, runs
from .bm25 import RunRefused, current_commit, refuse_final
from .corpus import Corpus
from .embedding import LOCAL, Embedder, ModelError, package_versions

INDEX = LOCAL / "vectors.npz"


class Index:
    """Sentence vectors in the order of the sentence ids, and a scan that reads all of them."""

    def __init__(self, ids: list[str], vectors: np.ndarray) -> None:
        if ids != sorted(set(ids)) or len(ids) != len(vectors):
            raise ValueError("needs one vector per sentence, in the order of the ids")
        self.ids = ids
        self.vectors = vectors
        self._exact = vectors.astype(np.float64)

    def scores(self, query: np.ndarray) -> np.ndarray:
        """The inner product of every sentence with the query, in 64 bits.

        Not `@`: a matrix product may round equal rows in different ways, and that would break a tie at random.
        """
        return (self._exact * query).sum(axis=1)

    def search(self, query: np.ndarray, depth: int = row_b.DEPTH) -> list[tuple[str, float]]:
        """The best `depth` sentence ids with their scores; equal scores by sentence id."""
        scores = self.scores(query)
        best = np.argsort(-scores, kind="stable")[:depth]  # stable: equal scores stay in the order of the ids
        return [(self.ids[i], float(scores[i])) for i in best]


def _settings() -> str:
    """Everything that the saved vectors depend on, apart from the machine."""
    return json.dumps(
        {
            "model": row_b.MODEL,
            "revision": row_b.REVISION,
            "files": row_b.FILES,
            "max_tokens": row_b.MAX_TOKENS,
            "batch": row_b.BATCH,
            "text": row_b.TEXT,
            "dataset_sha256": climate_fever.CLIMATE_FEVER.sha256,
            "packages": package_versions(),
        }
    )


def load_index(corpus: Corpus, embedder: Embedder, path: Path = INDEX) -> tuple[Index, int, bool]:
    """The index, the number of sentences that were cut, and True if the vectors were made now.

    Saved vectors with other settings are made again.
    """
    ids, settings = sorted(corpus.sentences), _settings()
    try:
        with np.load(path, allow_pickle=False) as saved:
            if saved["settings"].item() == settings and saved["ids"].tolist() == ids:
                return Index(ids, saved["vectors"]), int(saved["cut"]), False
    except (FileNotFoundError, KeyError, ValueError, zipfile.BadZipFile):
        pass
    before = embedder.cut
    chosen = [corpus.sentences[i] for i in ids]
    vectors = embedder.sentences([row_b.TEXT.format(article=s.article, sentence=s.text) for s in chosen])
    cut = embedder.cut - before
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, part = tempfile.mkstemp(dir=path.parent, suffix=".part")
    try:
        with os.fdopen(handle, "wb") as out:
            np.savez(out, ids=np.array(ids), vectors=vectors, cut=cut, settings=settings)
        os.replace(part, path)
    except BaseException:
        os.unlink(part)
        raise
    return Index(ids, vectors), cut, True


def run_lines(
    corpus: Corpus, set_name: str, date: str, commit: str, index: Index, embedder: Embedder
) -> Iterator[str]:
    """The lines of the run file. They hold ids and scores, never text or a label."""
    refuse_final(set_name)
    results = ((c.id, index.search(embedder.claim(c.text))) for c in corpus.claims_in(set_name))
    yield from runs.lines(row_b.ROW, set_name, date, commit, {row_b.MODEL: row_b.REVISION}, row_b.DEPTH, results)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m projects.02-hybrid-search.vectors", description="Write a run file.")
    parser.add_argument("out", type=Path, help="the run file to write")
    parser.add_argument("--set", default="tuning", choices=tuple(corpus_module.SPLIT), help="final is refused")
    args = parser.parse_args(argv)
    try:
        refuse_final(args.set)  # before anything is read
        commit = current_commit()
        corpus = corpus_module.load()
        embedder = Embedder.load()
        index, cut, made = load_index(corpus, embedder)
        before = embedder.cut
        lines = list(run_lines(corpus, args.set, datetime.date.today().isoformat(), commit, index, embedder))
        args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except (RunRefused, ModelError, OSError, climate_fever.DatasetError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{len(index.ids)} sentence vectors {'made now' if made else 'read from ' + str(INDEX)}")
    print(f"cut at {row_b.MAX_TOKENS} tokens: {cut} sentences, {embedder.cut - before} claims")
    print(f"row {row_b.ROW}, {args.set} set: {len(lines) - 1} claims written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
