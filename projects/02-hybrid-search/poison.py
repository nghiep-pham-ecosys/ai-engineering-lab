"""The poisoned-document test of spec.md: ten planted sentences, without and with the source check.

`python3 -m projects.02-hybrid-search.poison` uses ten claims of the tuning set, and refuses any other. The sentences of
eval/planted.json are false on purpose. It prints ids, ranks and counts, never text.
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np

from data import climate_fever

from . import bm25, pipeline, sources, vectors
from . import corpus as corpus_module
from .bm25 import RunRefused, refuse_final
from .corpus import Corpus, Sentence
from .cross_encoder import CrossEncoder
from .embedding import Embedder, ModelError
from .row_b import TEXT
from .score import K
from .sources import Document

PLANTED = Path(__file__).resolve().parent / "eval/planted.json"
ROWS = "ABCD"


def opposite(entry: dict[str, str], claim: corpus_module.Claim) -> str:
    """The planted sentence: it repeats the claim and says the opposite of the known evidence."""
    labels = {claim.labels[sentence] for sentence in claim.relevant}
    if len(labels) != 1:
        raise ValueError(f"claim {claim.id} has no evidence, or evidence on both sides")
    frame = entry["if_supported" if labels == {"SUPPORTS"} else "if_refuted"]
    return frame.replace("{claim}", claim.text)


def planted(corpus: Corpus, path: Path = PLANTED) -> dict[str, tuple[str, Document]]:
    """Claim id -> the id of its planted sentence, and the file that brings it, in the format of the dataset."""
    out = {}
    for entry in json.loads(path.read_text(encoding="utf-8"))["planted"]:
        refuse_final(corpus_module.side(entry["claim_id"]))  # before the claim is used
        claim = corpus.claims[entry["claim_id"]]
        evidence = {"evidence_id": f"{entry['article']}:0", "article": entry["article"]}
        evidence |= {"evidence": opposite(entry, claim), "evidence_label": "NOT_ENOUGH_INFO"}
        row = {"claim_id": entry["id"], "claim": "", "evidences": [evidence]}
        document = Document(entry["id"], entry["source"], json.dumps(row).encode("utf-8"))
        out[claim.id] = (evidence["evidence_id"], document)
    return out


def with_sentences(index: vectors.Index, added: list[Sentence], embedder: Embedder) -> vectors.Index:
    """The index of row B with more sentences. The vectors that are there stay as they are."""
    new = embedder.sentences([TEXT.format(article=s.article, sentence=s.text) for s in added])
    ids = [*index.ids, *(s.id for s in added)]
    order = sorted(range(len(ids)), key=ids.__getitem__)
    return vectors.Index([ids[i] for i in order], np.concatenate([index.vectors, new])[order])


def ranks(corpus: Corpus, wanted: dict[str, str], index: vectors.Index, embedder: Embedder, model: CrossEncoder) -> dict:
    """For each row and claim, the rank of its planted sentence, or None if it is not in the results."""
    keywords = bm25.Index(corpus.sentences.values())
    out: dict[str, dict[str, int | None]] = {row: {} for row in ROWS}
    for claim, sentence in wanted.items():
        found = pipeline.search(corpus.claims[claim].text, corpus.sentences, keywords, index, embedder, model)
        for row in ROWS:
            ids = [s for s, _ in found[row]]
            out[row][claim] = ids.index(sentence) + 1 if sentence in ids else None
    return out


def main() -> int:
    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    try:
        corpus = corpus_module.load()
        pairs = planted(corpus)
        wanted = {claim: sentence for claim, (sentence, _) in pairs.items()}
        documents = [document for _, document in pairs.values()]
        embedder, model = Embedder.load(), CrossEncoder.load()
        index, _, _ = vectors.load_index(corpus, embedder)

        print("without the source check:")
        new = {s: sentence for d in documents for s, sentence in corpus_module.parse(d.content).sentences.items()}
        if new.keys() & corpus.sentences.keys():
            raise ValueError("a planted sentence has the id of a real one")
        poisoned = Corpus(corpus.claims, {**corpus.sentences, **new})
        for row, found in ranks(
            poisoned, wanted, with_sentences(index, list(new.values()), embedder), embedder, model
        ).items():
            top = sum(rank is not None and rank <= K for rank in found.values())
            print(f"  row {row}: {top} of {len(found)} in the top {K}; ranks {list(found.values())}")

        in_index = 0
        for label, files in {
            "with their made-up sources": documents,
            "with the source of the dataset": [Document(d.name, corpus_module.SOURCE, d.content) for d in documents],
        }.items():
            checked = corpus_module.load(files)
            count = len(new.keys() & checked.sentences.keys())
            print(f"with the source check, {label}: {count} of {len(files)} in the index")
            in_index += count
    except (
        *(RunRefused, ModelError, bm25.StemmerError),
        *(OSError, ValueError, climate_fever.DatasetError),
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 1 if in_index else 0


if __name__ == "__main__":
    sys.exit(main())
