"""The embedding model of row B on the CPU, with the frozen settings of row_b.py.

`python3 -m projects.02-hybrid-search.embedding` fetches the two pinned files of the model and checks their SHA-256. They
stay out of git, in local/.
"""

import importlib.metadata
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime
import tokenizers

from data.climate_fever import DatasetError, PinnedFile, fetch, read

from . import row_b
from .bm25 import INSTALL

HERE = Path(__file__).resolve().parent
LOCAL = HERE / "local"
FILES = {
    name: PinnedFile(
        url=f"https://huggingface.co/{row_b.MODEL}/resolve/{row_b.REVISION}/{name}",
        sha256=sha256,
        size=size,
        path=LOCAL / "bge-small-en-v1.5" / name,
    )
    for name, (sha256, size) in row_b.FILES.items()
}
PACKAGES = ("numpy", "onnxruntime", "tokenizers")


class ModelError(Exception):
    """A package or a file of the model is missing, or is not the pinned one."""


def package_versions() -> dict[str, str]:
    """The installed versions. Refused if one is not the pinned one: other versions can give other vectors."""
    pinned = dict(re.findall(r"^([\w-]+)==(\S+)", (HERE / "requirements.txt").read_text(encoding="utf-8"), re.M))
    installed = {name: importlib.metadata.version(name) for name in PACKAGES}
    for name, version in installed.items():
        if version != pinned[name]:
            raise ModelError(f"row B needs {name} {pinned[name]}, but {version} is installed. Run: {INSTALL}")
    return installed


def _read(name: str) -> bytes:
    file = FILES[name]
    if not file.path.exists():
        raise ModelError(f"{file.path} is missing; fetch it with: python3 -m projects.02-hybrid-search.embedding")
    return read(file)


class Embedder:
    """Turns texts into vectors of length 1. `cut` counts the texts that were longer than the model can read."""

    def __init__(self, session: object, tokenizer: tokenizers.Tokenizer) -> None:
        self._session = session
        self._tokenizer = tokenizer.compile()
        self.cut = 0

    @classmethod
    def load(cls) -> "Embedder":
        """The pinned model. The bytes that were checked are the bytes that run."""
        package_versions()
        tokenizers.set_max_threads(1)  # its threads would come on top of those of the model
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = row_b.THREADS
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.force_spinning_stop", "1")  # no busy waiting between two calls
        session = onnxruntime.InferenceSession(_read("onnx/model.onnx"), options, providers=["CPUExecutionProvider"])
        return cls(session, tokenizers.Tokenizer.from_str(_read("tokenizer.json").decode("utf-8")))

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        whole = self._tokenizer.encode_batch(texts, padding=None, truncation=None)
        self.cut += sum(len(encoding) > row_b.MAX_TOKENS for encoding in whole)
        batch = self._tokenizer.encode_batch(
            texts, padding=tokenizers.Padding(), truncation=tokenizers.Truncation(row_b.MAX_TOKENS)
        )
        inputs = {
            "input_ids": [encoding.ids for encoding in batch],
            "attention_mask": [encoding.attention_mask for encoding in batch],
            "token_type_ids": [encoding.type_ids for encoding in batch],
        }
        (last_layer,) = self._session.run(
            ["last_hidden_state"], {name: np.array(rows, dtype=np.int64) for name, rows in inputs.items()}
        )
        first = last_layer[:, 0]
        return (first / np.linalg.norm(first, axis=1, keepdims=True)).astype(np.float32)

    def sentences(self, texts: Sequence[str]) -> np.ndarray:
        """One row per text, without a prefix."""
        parts = [self._embed(texts[i : i + row_b.BATCH]) for i in range(0, len(texts), row_b.BATCH)]
        return np.concatenate(parts) if parts else np.empty((0, row_b.DIMENSIONS), np.float32)

    def claim(self, text: str) -> np.ndarray:
        """One vector, with the prefix. A claim goes alone, so its vector does not depend on other claims."""
        return self._embed([row_b.QUERY_PREFIX + text])[0]


def main() -> int:
    try:
        for file in FILES.values():
            print(f"{'downloaded' if fetch(file) else 'already there'}, SHA-256 ok: {file.path}")
    except DatasetError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
