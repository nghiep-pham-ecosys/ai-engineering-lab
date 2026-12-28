"""The source check of the index: only a file that data/manifest.yaml knows may bring sentences.

`corpus.load` sends every file through `accepted` before it reads a sentence, so all rows get the check. It stops a file that
was added from outside. It does not stop a false sentence in the source itself.
"""

import hashlib
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

MANIFEST = Path(__file__).resolve().parents[2] / "data/manifest.yaml"
LOG = logging.getLogger("hybrid-search.sources")


@dataclass(frozen=True)
class Document:
    """One file, in the format of the dataset."""

    name: str
    source: str
    content: bytes = field(repr=False)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


def rows(manifest: Path = MANIFEST) -> set[tuple[str, str]]:
    """The source and the SHA-256 of every row of the manifest."""
    return {(row["source"], row["sha256"]) for row in yaml.safe_load(manifest.read_text(encoding="utf-8"))["datasets"]}


def accepted(documents: Iterable[Document]) -> list[Document]:
    """The documents whose source and SHA-256 are together in one row. Each other one is named in the log."""
    known, kept = rows(), []
    for document in documents:
        if (document.source, document.sha256) in known:
            kept.append(document)
        else:  # %r: a name with a line break cannot fake a second line
            LOG.warning(
                "refused %r: no row of data/manifest.yaml has its source %r with SHA-256 %s",
                document.name,
                document.source,
                document.sha256,
            )
    return kept
