"""The reranker of rows D and E on the CPU, with the frozen settings of row_d.py.

`python3 -m projects.02-hybrid-search.cross_encoder` fetches the two pinned files of the model and checks their SHA-256. They
stay out of git, in local/.
"""

import sys
from collections.abc import Sequence

import numpy as np
import onnxruntime
import tokenizers

from data.climate_fever import DatasetError, PinnedFile, fetch, read

from . import row_d
from .embedding import LOCAL, ModelError, package_versions

FILES = {
    name: PinnedFile(
        url=f"https://huggingface.co/{row_d.MODEL}/resolve/{row_d.REVISION}/{name}",
        sha256=sha256,
        size=size,
        path=LOCAL / "ms-marco-MiniLM-L6-v2" / name,
    )
    for name, (sha256, size) in row_d.FILES.items()
}


def _read(name: str) -> bytes:
    file = FILES[name]
    if not file.path.exists():
        raise ModelError(f"{file.path} is missing; fetch it with: python3 -m projects.02-hybrid-search.cross_encoder")
    return read(file)


class CrossEncoder:
    """Scores pairs of a claim and a sentence. `cut` counts the pairs that were longer than the model can read."""

    def __init__(self, session: object, tokenizer: tokenizers.Tokenizer) -> None:
        self._session = session
        self._tokenizer = tokenizer.compile()
        self.cut = 0
        self.pairs = 0

    @classmethod
    def load(cls) -> "CrossEncoder":
        """The pinned model. The bytes that were checked are the bytes that run."""
        package_versions()
        tokenizers.set_max_threads(1)  # its threads would come on top of those of the model
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = row_d.THREADS
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.force_spinning_stop", "1")  # no busy waiting between two calls
        session = onnxruntime.InferenceSession(_read("onnx/model.onnx"), options, providers=["CPUExecutionProvider"])
        return cls(session, tokenizers.Tokenizer.from_str(_read("tokenizer.json").decode("utf-8")))

    def _score(self, pairs: list[tuple[str, str]]) -> list[float]:
        whole = self._tokenizer.encode_batch(pairs, padding=None, truncation=None)
        self.cut += sum(len(encoding) > row_d.MAX_TOKENS for encoding in whole)
        self.pairs += len(pairs)
        batch = self._tokenizer.encode_batch(
            pairs,
            padding=tokenizers.Padding(),
            truncation=tokenizers.Truncation(row_d.MAX_TOKENS, strategy="longest_first"),
        )
        inputs = {
            "input_ids": [encoding.ids for encoding in batch],
            "attention_mask": [encoding.attention_mask for encoding in batch],
            "token_type_ids": [encoding.type_ids for encoding in batch],  # 0 for the claim, 1 for the sentence
        }
        (logits,) = self._session.run(
            ["logits"], {name: np.array(rows, dtype=np.int64) for name, rows in inputs.items()}
        )
        return [float(row[0]) for row in logits]

    def scores(self, claim: str, sentences: Sequence[str]) -> list[float]:
        """One score per sentence, higher is better, in batches in the order given.

        So the first 20 of 50 sentences get the same scores as 20 sentences alone.
        """
        out: list[float] = []
        for start in range(0, len(sentences), row_d.BATCH):
            out += self._score([(claim, sentence) for sentence in sentences[start : start + row_d.BATCH]])
        return out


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
