"""Project 2: row B and the pgvector check, without the model, the dataset or a database.

The tokenizer is real, with a small made-up vocabulary. The model and Postgres are fakes. All texts are synthetic.
"""

import contextlib
import importlib
import importlib.metadata
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import psycopg
import tokenizers
import yaml

from netguard import no_sockets

corpus = importlib.import_module("projects.02-hybrid-search.corpus")
embedding = importlib.import_module("projects.02-hybrid-search.embedding")
pgvector_check = importlib.import_module("projects.02-hybrid-search.pgvector_check")
row_a = importlib.import_module("projects.02-hybrid-search.row_a")
row_b = importlib.import_module("projects.02-hybrid-search.row_b")
score = importlib.import_module("projects.02-hybrid-search.score")
vectors = importlib.import_module("projects.02-hybrid-search.vectors")

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(vectors.__file__).parent
SPEC = (PROJECT / "spec.md").read_text(encoding="utf-8")
WORDS = "[PAD] [UNK] [CLS] [SEP] represent this sentence for searching relevant passages : solar wind acme .".split()
PAD, _, CLS, SEP = range(4)
PREFIX = [WORDS.index(w) for w in "represent this sentence for searching relevant passages :".split()]
SOLAR, WIND, ACME, STOP = range(12, 16)


def tokenizer(pair_end: tuple = ()) -> tokenizers.Tokenizer:
    """The same parts as the tokenizer file of the model, with 16 words. `pair_end` closes the template of a pair."""
    special = [
        {"id": i, "content": word, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False}
        | {"special": True}
        for i, word in enumerate(WORDS[:4])
    ]
    ends = [{"SpecialToken": {"id": word, "type_id": 0}} for word in ("[CLS]", "[SEP]")]
    single = [ends[0], {"Sequence": {"id": "A", "type_id": 0}}, ends[1]]
    settings = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": special,
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": True,
            "handle_chinese_chars": True,
            "strip_accents": None,
            "lowercase": True,
        },
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": single,
            "pair": [*single, {"Sequence": {"id": "B", "type_id": 1}}, *pair_end],
            "special_tokens": {w: {"id": w, "ids": [i], "tokens": [w]} for w, i in (("[CLS]", CLS), ("[SEP]", SEP))},
        },
        "decoder": None,
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": {word: i for i, word in enumerate(WORDS)},
        },
    }
    return tokenizers.Tokenizer.from_str(json.dumps(settings))


class FakeModel:
    """First token: (3 times the solar tokens + 1, 4 times the wind tokens, 0 ...). Every other token: large noise."""

    def __init__(self) -> None:
        self.inputs: list[dict] = []

    def run(self, outputs: list[str], inputs: dict) -> list[np.ndarray]:
        assert outputs == ["last_hidden_state"]
        self.inputs.append(inputs)
        ids = inputs["input_ids"]
        layer = np.full((*ids.shape, row_b.DIMENSIONS), 1e3, dtype=np.float32)
        layer[:, 0] = 0
        layer[:, 0, 0] = 3 * (ids == SOLAR).sum(axis=1) + 1e-3
        layer[:, 0, 1] = 4 * (ids == WIND).sum(axis=1)
        return [layer]


class SettingsTest(unittest.TestCase):
    """The settings against the table of the spec and against the page of the model (read 2026-12-28)."""

    def test_every_row_of_the_table(self) -> None:
        table = SPEC.split("### The frozen vectors and fusion")[1].split("\n\n")[2]
        rows = dict(re.findall(r"^\| ([^|]+?) \| ([^|]+?) \|$", table, re.M))
        row_c = importlib.import_module("projects.02-hybrid-search.row_c")
        self.assertEqual(
            rows,
            {
                "Part": "Value",
                "Model": f"`{row_b.MODEL}`, revision `{row_b.REVISION}`, file `onnx/model.onnx`",
                "Text of a sentence": "article title, a full stop, then the sentence, without a prefix",
                "Text of a claim": f"`{row_b.QUERY_PREFIX.strip()}`, a space, then the claim",
                "Longest input": f"{row_b.MAX_TOKENS} tokens with the prefix and 2 special tokens; the rest is cut",
                "Vector": f"last layer, first token, scaled to length 1; {row_b.DIMENSIONS} numbers of 32 bits",
                "Search": f"inner product with every sentence, top {row_b.DEPTH}; ties by sentence id",
                "Fusion": f"`1 / ({row_c.CONSTANT} + rank)` from each of the two lists of {row_c.DEPTH}, added up; "
                "ranks from 1; ties by sentence id",
            },
        )
        self.assertEqual((row_b.TEXT, row_b.DEPTH), (row_a.TEXT, row_a.DEPTH))

    def test_values_of_the_model_page(self) -> None:
        self.assertEqual(row_b.QUERY_PREFIX, "Represent this sentence for searching relevant passages: ")
        self.assertEqual((row_b.MAX_TOKENS, row_b.DIMENSIONS), (512, 384))

    def test_card_names_the_same_model(self) -> None:
        card = (PROJECT / "card.md").read_text(encoding="utf-8")
        self.assertIn(f"[`{row_b.MODEL}`](https://huggingface.co/{row_b.MODEL}), revision `{row_b.REVISION}`", card)

    def test_files_come_from_the_pinned_revision_and_stay_out_of_git(self) -> None:
        for name, file in embedding.FILES.items():
            self.assertEqual(file.url, f"https://huggingface.co/{row_b.MODEL}/resolve/{row_b.REVISION}/{name}")
            self.assertTrue(file.path.is_relative_to(PROJECT / "local"))
        self.assertTrue(vectors.INDEX.is_relative_to(PROJECT / "local"))
        self.assertIn("projects/*/local/", (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines())

    def test_requirements_pin_every_direct_package(self) -> None:
        wanted = re.findall(r"^([\w-]+)(?:\[\w+\])?==(\S+)", (PROJECT / "requirements.in").read_text("utf-8"), re.M)
        pinned = re.findall(r"^([\w-]+)==(\S+)", (PROJECT / "requirements.txt").read_text("utf-8"), re.M)
        self.assertLessEqual({*embedding.PACKAGES, "psycopg", "snowballstemmer"}, {name for name, _ in wanted})
        self.assertLessEqual(set(wanted), set(pinned))


class EmbedderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = FakeModel()
        self.embedder = embedding.Embedder(self.model, tokenizer())

    def test_only_a_claim_gets_the_prefix(self) -> None:
        self.embedder.claim("Solar wind")
        self.embedder.sentences(["Acme. Solar"])
        claim, sentence = (inputs["input_ids"].tolist() for inputs in self.model.inputs)
        self.assertEqual(claim, [[CLS, *PREFIX, SOLAR, WIND, SEP]])
        self.assertEqual(sentence, [[CLS, ACME, STOP, SOLAR, SEP]])

    def test_vector_is_the_first_token_scaled_to_length_1(self) -> None:
        found = self.embedder.sentences(["solar wind", "wind"])  # (3, 4) and (0, 4) before scaling
        self.assertEqual((found.dtype, found.shape), (np.float32, (2, 384)))
        np.testing.assert_allclose(found[:, :2], [[0.6, 0.8], [0, 1]], atol=1e-3)
        np.testing.assert_allclose(np.linalg.norm(found, axis=1), 1, atol=1e-6)
        np.testing.assert_allclose(self.embedder.claim("solar wind")[:2], [0.6, 0.8], atol=1e-3)

    def test_padding_is_masked(self) -> None:
        self.embedder.sentences(["solar solar", ""])
        (inputs,) = self.model.inputs
        self.assertEqual(inputs["input_ids"].tolist(), [[CLS, SOLAR, SOLAR, SEP], [CLS, SEP, PAD, PAD]])
        self.assertEqual(inputs["attention_mask"].tolist(), [[1, 1, 1, 1], [1, 1, 0, 0]])
        self.assertEqual(inputs["token_type_ids"].tolist(), [[0] * 4] * 2)

    def test_long_text_is_cut_and_counted(self) -> None:
        self.embedder.sentences(["solar " * 510, "wind " * 511])  # 512 and 513 tokens with the special ones
        self.assertEqual(self.embedder.cut, 1)
        (inputs,) = self.model.inputs
        self.assertEqual(inputs["input_ids"].shape, (2, 512))
        self.assertEqual(inputs["input_ids"][:, 0].tolist(), [CLS, CLS])
        self.assertEqual(inputs["input_ids"][:, -1].tolist(), [SEP, SEP])
        self.embedder.claim("solar " * 502)  # the 8 tokens of the prefix count too
        self.assertEqual(self.embedder.cut, 1)
        self.embedder.claim("solar " * 503)
        self.assertEqual(self.embedder.cut, 2)

    def test_batches(self) -> None:
        found = self.embedder.sentences(["solar"] * row_b.BATCH + ["wind"])
        self.assertEqual([len(inputs["input_ids"]) for inputs in self.model.inputs], [row_b.BATCH, 1])
        self.assertEqual(len(found), row_b.BATCH + 1)
        self.assertGreater(found[-1, 1], 0.9)
        self.assertEqual(self.embedder.sentences([]).shape, (0, 384))


class PinnedModelTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "model.onnx"
        file = mock.Mock(wraps=embedding.FILES["onnx/model.onnx"], path=self.path)
        file.check = embedding.FILES["onnx/model.onnx"].check
        patch = mock.patch.dict(embedding.FILES, {"onnx/model.onnx": file})
        patch.start()
        self.addCleanup(patch.stop)

    def test_missing_model_names_the_command(self) -> None:
        with no_sockets(), self.assertRaisesRegex(embedding.ModelError, "projects.02-hybrid-search.embedding"):
            embedding.Embedder.load()

    def test_other_model_is_refused_before_it_runs(self) -> None:
        self.path.write_bytes(b"another model")
        with (
            mock.patch.object(embedding.onnxruntime, "InferenceSession") as session,
            self.assertRaisesRegex(embedding.DatasetError, "not the pinned file"),
        ):
            embedding.Embedder.load()
        session.assert_not_called()

    def test_other_package_version_is_refused(self) -> None:
        self.assertEqual(set(embedding.package_versions()), set(embedding.PACKAGES))
        with (
            mock.patch.object(importlib.metadata, "version", return_value="0.1"),
            self.assertRaisesRegex(embedding.ModelError, "needs numpy .* but 0.1 is installed. Run: "),
        ):
            embedding.package_versions()


def unit(*numbers: float) -> np.ndarray:
    row = np.zeros(row_b.DIMENSIONS, np.float32)
    row[: len(numbers)] = numbers
    return row / np.linalg.norm(row)


class IndexTest(unittest.TestCase):
    def test_order_and_scores(self) -> None:
        index = vectors.Index(["a", "b", "c"], np.stack([unit(0, 1), unit(3, 4), unit(1, 0)]))
        found = index.search(unit(1, 0))
        self.assertEqual([sentence for sentence, _ in found], ["c", "b", "a"])
        for (_, actual), wanted in zip(found, (1, 0.6, 0), strict=True):
            self.assertAlmostEqual(actual, wanted, places=6)
        self.assertEqual(index.search(unit(1, 0), 1), found[:1])

    def test_equal_vectors_tie_and_go_by_id_as_text_also_at_the_cut(self) -> None:
        random = np.random.default_rng(1)
        same, query = unit(*random.normal(size=384)), unit(*random.normal(size=384))
        ids = sorted(f"Acme:{i}" for i in range(203))
        best = same if same @ query > 0 else -same
        found = vectors.Index(ids, np.stack([-best, best, best] * 67 + [best, -best])).search(query)
        expected = [sentence for i, sentence in enumerate(ids[:201]) if i % 3]  # two groups of ties, mixed
        self.assertEqual([sentence for sentence, _ in found], expected[:50])
        self.assertEqual(len({value for _, value in found}), 1)

    def test_ids_must_be_sorted_and_different(self) -> None:
        for ids in (["b", "a"], ["a", "a"], ["a"]):
            with self.subTest(ids), self.assertRaises(ValueError):
                vectors.Index(ids, np.stack([unit(1), unit(1)]))


def synthetic_corpus() -> object:
    claims = {
        str(n): corpus.Claim(str(n), f"Secret claim {n}: solar.", {"Acme:1": "SUPPORTS"}) for n in range(1, 31)
    }
    sentences = {
        f"Acme:{i}": corpus.Sentence(f"Acme:{i}", "Acme", f"Secret solar {'wind ' * (i - 1)}.") for i in range(1, 13)
    }
    return corpus.Corpus(claims, sentences)


class FolderCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.corpus = synthetic_corpus()
        self.model = FakeModel()
        self.embedder = embedding.Embedder(self.model, tokenizer())


class LoadIndexTest(FolderCase):
    def load(self) -> tuple:
        return vectors.load_index(self.corpus, self.embedder, self.folder / "local/vectors.npz")

    def test_vectors_are_made_once(self) -> None:
        self.corpus.sentences["Acme:1"] = corpus.Sentence("Acme:1", "Acme", "solar " * 600)
        index, cut, made = self.load()
        self.assertEqual((cut, made, index.ids), (1, True, sorted(self.corpus.sentences)))
        calls = len(self.model.inputs)
        again, cut, made = self.load()
        self.assertEqual((cut, made, len(self.model.inputs)), (1, False, calls))
        np.testing.assert_array_equal(again.vectors, index.vectors)
        self.assertEqual([p.name for p in (self.folder / "local").iterdir()], ["vectors.npz"])

    def test_other_settings_sentences_or_a_broken_file_make_them_again(self) -> None:
        self.load()
        with mock.patch.object(row_b, "MAX_TOKENS", 100):
            self.assertTrue(self.load()[2])
        self.assertTrue(self.load()[2])
        self.assertFalse(self.load()[2])
        self.corpus.sentences["Acme:99"] = corpus.Sentence("Acme:99", "Acme", "wind")
        self.assertTrue(self.load()[2])
        (self.folder / "local/vectors.npz").write_bytes(b"PK broken")
        self.assertTrue(self.load()[2])


class CommandTest(FolderCase):
    def command(self, *args: str, **commit: object) -> tuple[int, str]:
        text = io.StringIO()
        self.out = self.folder / "b.jsonl"
        with (
            mock.patch.object(vectors.corpus_module, "load", return_value=self.corpus) as self.load,
            mock.patch.object(vectors.Embedder, "load", return_value=self.embedder) as self.load_model,
            mock.patch.object(vectors.load_index, "__defaults__", (self.folder / "vectors.npz",)),
            mock.patch.object(vectors, "current_commit", **(commit or {"return_value": "c" * 40})),
            contextlib.redirect_stdout(text),
            contextlib.redirect_stderr(text),
        ):
            return vectors.main([str(self.out), *args]), text.getvalue()

    def test_run_file_fits_the_scorer_and_holds_no_text_or_label(self) -> None:
        code, printed = self.command()
        self.assertEqual(code, 0, printed)
        run = score.read_run(self.out)
        self.assertEqual((run.row, run.set, run.depth, run.commit), ("B", "tuning", 50, "c" * 40))
        self.assertEqual(run.models, {row_b.MODEL: row_b.REVISION})
        self.assertEqual(set(run.results), {c.id for c in self.corpus.claims_in("tuning")})
        self.assertEqual(set(score.claim_scores(run, self.corpus)["recall@10"].values()), {1.0})
        self.assertIn("cut at 512 tokens: 0 sentences, 0 claims", printed)
        content = self.out.read_text(encoding="utf-8") + printed
        for word in ("Secret", "secret", "solar", "SUPPORTS"):
            self.assertNotIn(word, content)

    def test_final_set_is_refused_before_anything_is_read(self) -> None:
        with mock.patch.object(vectors.Index, "search") as search:
            code, printed = self.command("--set", "final")
            with self.assertRaises(vectors.RunRefused):
                next(vectors.run_lines(self.corpus, "final", "2026-12-28", "c" * 40, mock.Mock(), self.embedder))
        self.assertEqual(code, 1)
        self.assertIn("no search on the final set", printed)
        for unused in (self.load, self.load_model, search):
            unused.assert_not_called()
        self.assertEqual(self.model.inputs, [])
        self.assertFalse(self.out.exists())

    def test_only_tuning_claims_are_embedded(self) -> None:
        with mock.patch.object(self.embedder, "claim", wraps=self.embedder.claim) as claim:
            self.assertEqual(self.command()[0], 0)
        self.assertEqual([call.args[0] for call in claim.call_args_list], [c.text for c in self.corpus.claims_in("tuning")])

    def test_no_commit_no_file(self) -> None:
        code, printed = self.command(side_effect=vectors.RunRefused("commit first"))
        self.assertEqual((code, printed), (1, "error: commit first\n"))
        self.assertFalse(self.out.exists())


class FakePostgres:
    """Holds the rows that COPY sends and answers the two queries of the check from them, in 32 bits."""

    def __init__(self, swap: bool = False, damage: bool = False) -> None:
        self.rows: dict[str, np.ndarray] = {}
        self.swap, self.damage, self.queries = swap, damage, 0

    __enter__ = cursor = lambda self: self

    def __exit__(self, *_: object) -> None:
        pass

    def copy(self, _: str) -> "FakePostgres":
        return self

    def write_row(self, row: tuple[str, str]) -> None:
        self.rows[row[0]] = np.array(json.loads(row[1]), dtype=np.float32)

    def execute(self, query: str, values: tuple = ()) -> mock.Mock:
        found: list = []
        if "::real[]" in query:
            found = [(i, (v * (1 + self.damage)).tolist()) for i, v in sorted(self.rows.items())]
        elif query == pgvector_check.SEARCH:
            self.queries += 1
            wanted = np.array(json.loads(values[0]), dtype=np.float32)
            found = sorted(((i, float(v @ wanted)) for i, v in self.rows.items()), key=lambda r: (-r[1], r[0]))
            found = found[: values[2]]
            if self.swap and self.queries == 1:
                found[0], found[1] = found[1], found[0]
        return mock.Mock(fetchall=lambda: found)


class PgvectorCheckTest(FolderCase):
    def command(self, postgres: object) -> tuple[int, str]:
        text = io.StringIO()
        with (
            mock.patch.object(pgvector_check.corpus_module, "load", return_value=self.corpus),
            mock.patch.object(pgvector_check.Embedder, "load", return_value=self.embedder),
            mock.patch.object(vectors.load_index, "__defaults__", (self.folder / "vectors.npz",)),
            mock.patch.object(psycopg, "connect", **postgres if isinstance(postgres, dict) else {"return_value": postgres}),
            contextlib.redirect_stdout(text),
            contextlib.redirect_stderr(text),
        ):
            return pgvector_check.main(), text.getvalue()

    def test_same_lists_for_every_tuning_claim_and_no_other(self) -> None:
        postgres, tuning = FakePostgres(), len(self.corpus.claims_in("tuning"))
        code, printed = self.command(postgres)
        self.assertEqual(code, 0, printed)
        self.assertIn(f"same top 10 in the same order: {tuning} of {tuning} tuning claims", printed)
        self.assertEqual((postgres.queries, set(postgres.rows)), (tuning, set(self.corpus.sentences)))
        self.assertNotIn("ecret", printed)

    def test_a_difference_fails_and_shows_its_size(self) -> None:
        code, printed = self.command(FakePostgres(swap=True))
        self.assertEqual(code, 1)
        self.assertRegex(printed, r"claim \d+: another order, exact scores at most \d\.\de-\d+ apart")

    def test_changed_vectors_fail(self) -> None:
        code, printed = self.command(FakePostgres(damage=True))
        self.assertEqual((code, printed), (1, "error: the stored vectors are not the vectors of the index\n"))

    def test_no_database(self) -> None:
        code, printed = self.command({"side_effect": psycopg.OperationalError("connection refused")})
        self.assertEqual((code, printed), (1, "error: connection refused\n"))

    def test_text_form_keeps_every_bit(self) -> None:
        vector = np.random.default_rng(2).normal(size=384).astype(np.float32)
        np.testing.assert_array_equal(np.array(json.loads(pgvector_check.literal(vector)), np.float32), vector)

    def test_ties_are_broken_as_in_the_exact_scan(self) -> None:
        self.assertIn('ORDER BY embedding <#> %s::vector, id COLLATE "C" LIMIT', pgvector_check.SEARCH)

    def test_compose_file(self) -> None:
        text = (ROOT / "infra/pgvector/compose.yaml").read_text(encoding="utf-8")
        service = yaml.safe_load(text)["services"]["postgres"]
        self.assertRegex(service["image"], r"@sha256:[0-9a-f]{64}$")
        settings = dict(part.split("=") for part in pgvector_check.DSN.split())
        self.assertEqual(service["ports"], [f"{settings['host']}:{settings['port']}:5432"])  # this machine only
        self.assertEqual((settings["host"], service["environment"]["POSTGRES_DB"]), ("127.0.0.1", settings["dbname"]))


if __name__ == "__main__":
    unittest.main()
