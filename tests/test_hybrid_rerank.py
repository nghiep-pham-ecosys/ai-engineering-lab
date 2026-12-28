"""Project 2: rows D and E, without the model or the dataset.

The tokenizer is real, with a small made-up vocabulary. The model is a fake. All texts are synthetic.
"""

import contextlib
import importlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import tokenizers

from data.climate_fever import CLIMATE_FEVER
from netguard import no_sockets
from test_hybrid_vectors import ACME, CLS, PAD, SEP, SOLAR, STOP, WIND, tokenizer

corpus = importlib.import_module("projects.02-hybrid-search.corpus")
cross_encoder = importlib.import_module("projects.02-hybrid-search.cross_encoder")
rerank = importlib.import_module("projects.02-hybrid-search.rerank")
row_a = importlib.import_module("projects.02-hybrid-search.row_a")
row_d = importlib.import_module("projects.02-hybrid-search.row_d")
row_e = importlib.import_module("projects.02-hybrid-search.row_e")
refusal = importlib.import_module("projects.02-hybrid-search.refusal")
score = importlib.import_module("projects.02-hybrid-search.score")

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(rerank.__file__).parent
SPEC = (PROJECT / "spec.md").read_text(encoding="utf-8")
COMMIT = "c" * 40
IDS = [str(n) for n in range(1, 60) if corpus.side(str(n)) == "tuning"][:2]


def pair_tokenizer() -> tokenizers.Tokenizer:
    """The tokenizer of the tests of row B, with the pair template of the reranker's own file."""
    return tokenizer(({"SpecialToken": {"id": "[SEP]", "type_id": 1}},))


class FakeModel:
    """The score of a pair is 10 times the wind tokens of the sentence, minus its solar tokens. The claim adds 1000."""

    def __init__(self) -> None:
        self.inputs: list[dict] = []

    def run(self, outputs: list[str], inputs: dict) -> list[np.ndarray]:
        assert outputs == ["logits"]
        self.inputs.append(inputs)
        ids, second = inputs["input_ids"], inputs["token_type_ids"] == 1
        wind = ((ids == WIND) & second).sum(axis=1) * 10 + ((ids == WIND) & ~second).sum(axis=1) * 1000
        return [(wind - ((ids == SOLAR) & second).sum(axis=1)).astype(np.float32)[:, None]]


class SettingsTest(unittest.TestCase):
    def test_every_row_of_the_table(self) -> None:
        table = SPEC.split("### The frozen reranker and refusal limits")[1].split("\n\n")[2]
        rows = dict(re.findall(r"^\| ([^|]+?) \| ([^|]+?) \|$", table, re.M))
        self.assertEqual(
            rows,
            {
                "Part": "Value",
                "Model": f"`{row_d.MODEL}`, revision `{row_d.REVISION}`, file `onnx/model.onnx`",
                "Pair": "the claim unchanged, then the sentence; segment ids 0 and 1",
                "Text of a sentence": "article title, a full stop, then the sentence",
                "Longest input": f"{row_d.MAX_TOKENS} tokens for the pair with 3 special tokens; the longer text is cut first",
                "Score": "the one output of the model, unchanged; ties by sentence id",
                "Row D": f"the first {row_d.DEPTH} results of row {row_d.INPUT}",
                "Row E": f"the first {row_e.DEPTH} results of row {row_e.INPUT}",
                "Refusal limit, row A": f"{refusal.LIMITS['A']}",
                "Refusal limit, row D": f"{row_d.LIMIT}",
                "Refusal limit, row E": f"{row_e.LIMIT}",
            },
        )
        self.assertEqual((row_d.INPUT, row_e.INPUT, row_d.TEXT), ("C", "A", row_a.TEXT))

    def test_grid_and_choice(self) -> None:
        self.assertIn(f"reranking depth {row_d.GRID[0]} or {row_d.GRID[1]}", " ".join(SPEC.split()))
        self.assertIn(row_d.DEPTH, row_d.GRID)
        self.assertEqual(row_e.DEPTH, row_d.DEPTH)
        self.assertLessEqual(max(row_d.GRID), min(rerank.DEPTHS.values()))
        self.assertEqual((row_d.BATCH, row_d.THREADS), (10, 4))

    def test_model_is_the_one_of_the_card_and_of_adr_0002(self) -> None:
        card = (PROJECT / "card.md").read_text(encoding="utf-8")
        self.assertIn(f"[`{row_d.MODEL}`](https://huggingface.co/{row_d.MODEL}), revision `{row_d.REVISION}`", card)
        adr = (ROOT / "docs/adr/0002-hybrid-search-corpus-models-runtime.md").read_text(encoding="utf-8")
        self.assertIn(f"(https://huggingface.co/{row_d.MODEL})", adr)

    def test_files_come_from_the_pinned_revision_and_stay_out_of_git(self) -> None:
        self.assertEqual(set(cross_encoder.FILES), {"onnx/model.onnx", "tokenizer.json"})
        for name, file in cross_encoder.FILES.items():
            self.assertEqual(file.url, f"https://huggingface.co/{row_d.MODEL}/resolve/{row_d.REVISION}/{name}")
            self.assertEqual((file.sha256, file.size), row_d.FILES[name])
            self.assertTrue(file.path.is_relative_to(PROJECT / "local"))


class CrossEncoderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = FakeModel()
        self.encoder = cross_encoder.CrossEncoder(self.model, pair_tokenizer())

    def test_claim_goes_first_and_padding_is_masked(self) -> None:
        found = self.encoder.scores("Solar", ["Acme. Wind", "wind"])
        (inputs,) = self.model.inputs
        self.assertEqual(
            inputs["input_ids"].tolist(), [[CLS, SOLAR, SEP, ACME, STOP, WIND, SEP], [CLS, SOLAR, SEP, WIND, SEP, PAD, PAD]]
        )
        self.assertEqual(inputs["token_type_ids"].tolist(), [[0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 0, 0]])
        self.assertEqual(inputs["attention_mask"].tolist(), [[1] * 7, [1] * 5 + [0] * 2])
        self.assertEqual(found, [10.0, 10.0])

    def test_the_longer_text_is_cut_and_counted(self) -> None:
        self.encoder.scores("solar", ["wind " * 508, "wind " * 509])  # 512 and 513 tokens with the 3 special ones
        self.assertEqual((self.encoder.cut, self.encoder.pairs), (1, 2))
        (inputs,) = self.model.inputs
        self.assertEqual(inputs["input_ids"].shape, (2, 512))
        self.assertEqual(inputs["input_ids"][:, :3].tolist(), [[CLS, SOLAR, SEP]] * 2)
        self.assertEqual(inputs["input_ids"][:, -1].tolist(), [SEP, SEP])
        self.encoder.scores("solar " * 600, ["wind"])  # a long claim leaves the sentence whole
        self.assertEqual(self.model.inputs[-1]["input_ids"][0, -3:].tolist(), [SEP, WIND, SEP])

    def test_batches_keep_the_order_given(self) -> None:
        texts = ["wind " * n for n in range(25)]
        self.assertEqual(self.encoder.scores("acme", texts), [10.0 * n for n in range(25)])
        self.assertEqual([len(inputs["input_ids"]) for inputs in self.model.inputs], [10, 10, 5])
        self.assertEqual(self.encoder.scores("acme", []), [])

    def test_the_first_20_of_50_are_scored_as_20_alone(self) -> None:
        texts = ["wind " * (n % 7) for n in range(50)]
        long = self.encoder.scores("acme", texts)
        whole, self.model.inputs = self.model.inputs, []
        self.assertEqual(self.encoder.scores("acme", texts[:20]), long[:20])
        for one, other in zip(self.model.inputs, whole[:2], strict=True):
            np.testing.assert_array_equal(one["input_ids"], other["input_ids"])


class PinnedModelTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "model.onnx"
        real = cross_encoder.FILES["onnx/model.onnx"]
        file = mock.Mock(path=self.path, check=real.check)
        patch = mock.patch.dict(cross_encoder.FILES, {"onnx/model.onnx": file})
        patch.start()
        self.addCleanup(patch.stop)

    def test_missing_model_names_the_command(self) -> None:
        with no_sockets(), self.assertRaisesRegex(cross_encoder.ModelError, "projects.02-hybrid-search.cross_encoder"):
            cross_encoder.CrossEncoder.load()

    def test_other_model_is_refused_before_it_runs(self) -> None:
        self.path.write_bytes(b"another model")
        with (
            mock.patch.object(cross_encoder.onnxruntime, "InferenceSession") as session,
            self.assertRaisesRegex(cross_encoder.DatasetError, "not the pinned file"),
        ):
            cross_encoder.CrossEncoder.load()
        session.assert_not_called()

    def test_other_package_version_is_refused(self) -> None:
        with (
            mock.patch.object(cross_encoder, "package_versions", side_effect=cross_encoder.ModelError("another version")),
            self.assertRaisesRegex(cross_encoder.ModelError, "another version"),
        ):
            cross_encoder.CrossEncoder.load()


@unittest.skipUnless(all(f.path.exists() for f in cross_encoder.FILES.values()), "the model is not fetched (never in CI)")
class RealModelTest(unittest.TestCase):
    def test_example_of_the_model_page(self) -> None:
        # The page (read 2026-12-28) gives 8.607138 and -4.320078 for this example.
        found = cross_encoder.CrossEncoder.load().scores(
            "How many people live in Berlin?",
            [
                "Berlin had a population of 3,520,031 registered inhabitants in an area of 891.82 square kilometers.",
                "Berlin is well known for its museums.",
            ],
        )
        for actual, wanted in zip(found, (8.607138, -4.320078), strict=True):
            self.assertAlmostEqual(actual, wanted, places=4)


class RerankCase(unittest.TestCase):
    """Two tuning claims. The sentence "Acme:<n>" has n mod 7 wind tokens, so the fake model gives it 10 (n mod 7)."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.out = self.folder / "out.jsonl"
        sentences = {
            f"Acme:{n}": corpus.Sentence(f"Acme:{n}", "Acme", "Secret " + "wind " * (n % 7)) for n in range(1, 61)
        }
        claims = {i: corpus.Claim(i, "Secret claim: solar.", {"Acme:6": "SUPPORTS"}) for i in IDS}
        self.corpus = corpus.Corpus(claims, sentences)
        self.encoder = cross_encoder.CrossEncoder(FakeModel(), pair_tokenizer())
        self.first_50 = [f"Acme:{n}" for n in range(1, 51)]

    def write(self, row: str, results: dict, **changes: object) -> Path:
        meta = {"row": row, "set": "tuning", "date": "2026-12-28", "commit": COMMIT, "depth": 50}
        meta |= {"dataset_sha256": CLIMATE_FEVER.sha256, "models": {} if row == "A" else {"example-model": "rev1"}}
        lines = [meta | changes]
        lines += [{"claim_id": c, "results": [[s, -i] for i, s in enumerate(r)]} for c, r in results.items()]
        path = self.folder / f"{row}-{len(list(self.folder.iterdir()))}.jsonl"
        path.write_text("\n".join(map(json.dumps, lines)), encoding="utf-8")
        return path

    def command(self, *args: object) -> tuple[int, str]:
        text = io.StringIO()
        with (
            mock.patch.object(rerank, "current_commit", return_value=COMMIT),
            mock.patch.object(rerank.corpus_module, "load", return_value=self.corpus) as self.load,
            mock.patch.object(rerank.CrossEncoder, "load", return_value=self.encoder) as self.load_model,
            contextlib.redirect_stdout(text),
            contextlib.redirect_stderr(text),
        ):
            return rerank.main([str(arg) for arg in args]), text.getvalue()


class RowsTest(RerankCase):
    def test_rows_d_and_e(self) -> None:
        for source, made, models in (("C", "D", {"example-model": "rev1"}), ("A", "E", {})):
            with self.subTest(made):
                self.encoder.pairs = 0
                code, printed = self.command(self.write(source, {IDS[0]: self.first_50, IDS[1]: []}), self.out)
                self.assertEqual(code, 0, printed)
                run = score.read_run(self.out)
                self.assertEqual((run.row, run.set, run.depth, run.commit), (made, "tuning", row_d.DEPTH, COMMIT))
                self.assertEqual(run.models, models | {row_d.MODEL: row_d.REVISION})
                kept = self.first_50[: row_d.DEPTH]
                wanted = sorted(kept, key=lambda s: (-(int(s.split(":")[1]) % 7), s))  # ties by id as text
                self.assertEqual(run.results, {IDS[0]: wanted, IDS[1]: []})
                self.assertIn(f"{len(kept)} pairs scored; cut at 512 tokens: 0", printed)
                content = self.out.read_text(encoding="utf-8") + printed
                for word in ("Secret", "secret", "solar", "wind", "SUPPORTS"):
                    self.assertNotIn(word, content)

    def test_the_model_reads_the_title_and_the_unchanged_claim(self) -> None:
        with mock.patch.object(self.encoder, "scores", return_value=[1.0]) as scores:
            rerank.rerank("CO2 claim", ["Acme:1"], self.corpus.sentences, self.encoder)
        scores.assert_called_once_with("CO2 claim", ["Acme. Secret wind "])

    def test_depth_cuts_the_input(self) -> None:
        found = rerank.rerank("solar", self.first_50, self.corpus.sentences, self.encoder, 20)
        self.assertEqual({s for s, _ in found}, set(self.first_50[:20]))
        self.assertEqual(found[0], ("Acme:13", 60.0))

    def test_final_set_is_refused_before_the_dataset_is_read(self) -> None:
        good = self.write("C", {i: [] for i in IDS})
        for args in (
            [self.write("C", {"0": ["Acme:1"]}, set="final"), self.out],
            [self.write("A", {"0": ["Acme:1"]}, set="final"), self.out],
            [good, self.write("D", {"0": []}, set="final"), "--grid", self.write("A", {i: [] for i in IDS})],
            [good, self.write("D", {i: [] for i in IDS}), "--grid", self.write("A", {"0": []}, set="final")],
        ):
            with self.subTest(args), mock.patch.object(self.encoder, "scores") as scores:
                code, printed = self.command(*args)
                self.assertEqual(code, 1)
                self.assertIn("no search on the final set", printed)
                for unused in (self.load, self.load_model, scores):
                    unused.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_wrong_inputs(self) -> None:
        results = {i: [] for i in IDS}
        cases = {
            "expected row A or C, got row B": self.write("B", results),
            "expected row C with depth 50, got depth 20": self.write("C", results, depth=20),
            "another commit": self.write("C", results, commit="d" * 40),
            "does not have the claims": self.write("C", {IDS[0]: []}),
        }
        for message, path in cases.items():
            with self.subTest(message):
                code, printed = self.command(path, self.out)
                self.assertEqual(code, 1)
                self.assertIn(message, printed)
        self.assertFalse(self.out.exists())


class GridTest(RerankCase):
    def setUp(self) -> None:
        super().setUp()
        # Acme:41 is relevant and has the most wind, so only depth 50 finds it. Row A has nothing.
        labels = {"Acme:41": "SUPPORTS"}
        self.corpus = corpus.Corpus({i: corpus.Claim(i, "solar", labels) for i in IDS}, self.corpus.sentences)
        self.c = self.write("C", {i: self.first_50 for i in IDS})
        self.a = self.write("A", {i: [] for i in IDS})
        self.d = self.folder / "d.jsonl"
        self.assertEqual(self.command(self.c, self.d, "--depth", 50)[0], 0)

    def test_every_depth_from_one_run_without_the_model(self) -> None:
        code, printed = self.command(self.c, self.d, "--grid", self.a)
        self.assertEqual(code, 0, printed)
        self.load_model.assert_not_called()
        low, high = printed.split("depth 50: ")
        self.assertIn("depth 20: row D, tuning set: 2 claims scored", low)
        self.assertIn("recall@10  0.000", low)
        self.assertIn("recall@10  1.000", high)
        for part in (low, high):
            self.assertIn("gain of row D over row A", part)
            self.assertIn("gain of row D over row C", part)

    def test_wrong_inputs(self) -> None:
        cases = {
            "the grid needs rows C, D and A": [self.c, self.d, "--grid", self.c],
            "different commits": [self.write("C", {i: [] for i in IDS}, commit="d" * 40), self.d, "--grid", self.a],
            "not made from this row C": [self.write("C", {i: self.first_50[:9] for i in IDS}), self.d, "--grid", self.a],
            "with depth 50, got depth 20": [self.c, self.write("D", {i: [] for i in IDS}, depth=20), "--grid", self.a],
        }
        for message, args in cases.items():
            with self.subTest(message):
                code, printed = self.command(*args)
                self.assertEqual(code, 1)
                self.assertIn(message, printed)


if __name__ == "__main__":
    unittest.main()
