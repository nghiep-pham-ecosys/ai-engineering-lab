"""Project 2: the source check and the poisoned-document test. Claims and sentences are synthetic; the model is a fake."""

import contextlib
import hashlib
import importlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from data import climate_fever
from test_hybrid_corpus import synthetic_file
from test_hybrid_rerank import FakeModel as FakeReranker
from test_hybrid_rerank import pair_tokenizer
from test_hybrid_vectors import FakeModel, tokenizer

bm25 = importlib.import_module("projects.02-hybrid-search.bm25")
corpus = importlib.import_module("projects.02-hybrid-search.corpus")
cross_encoder = importlib.import_module("projects.02-hybrid-search.cross_encoder")
embedding = importlib.import_module("projects.02-hybrid-search.embedding")
pipeline = importlib.import_module("projects.02-hybrid-search.pipeline")
poison = importlib.import_module("projects.02-hybrid-search.poison")
sources = importlib.import_module("projects.02-hybrid-search.sources")
vectors = importlib.import_module("projects.02-hybrid-search.vectors")

FILE = json.loads(poison.PLANTED.read_text(encoding="utf-8"))
ENTRIES = FILE["planted"]


def document(name: str, source: str, sentence: str = "planted:0") -> object:
    evidence = {"evidence_id": sentence, "article": "Acme", "evidence": "Secret planted.", "evidence_label": "SUPPORTS"}
    row = {"claim_id": "1", "claim": "Secret other claim.", "evidences": [evidence]}
    return sources.Document(name, source, json.dumps(row).encode())


class SourceCheckTest(unittest.TestCase):
    """`corpus.load` with a manifest of its own. The dataset of the tests is a synthetic file."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.manifest = Path(tmp.name) / "manifest.yaml"
        self.content = synthetic_file(6)
        self.known = [(corpus.SOURCE, self.content)]
        for patch in (
            mock.patch.object(climate_fever, "read", return_value=self.content),
            mock.patch.object(sources.rows, "__defaults__", (self.manifest,)),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def load(self, *added: object) -> tuple[object, list[str]]:
        rows = [{"source": source, "sha256": hashlib.sha256(content).hexdigest()} for source, content in self.known]
        self.manifest.write_text(yaml.safe_dump({"datasets": rows}), encoding="utf-8")
        with self.assertLogs(sources.LOG) as logs:
            sources.LOG.info("start")  # assertLogs needs one line
            loaded = corpus.load(added)
        return loaded, logs.output[1:]

    def test_known_source_with_another_hash_and_known_hash_with_another_source(self) -> None:
        good = document("good", "https://example.com/good")
        self.known.append((good.source, good.content))
        wrong = [
            document("made-up", "https://example.com/made-up", "planted:1"),
            document("copy", corpus.SOURCE, "planted:2"),
            sources.Document("borrowed", corpus.SOURCE, good.content),  # both are known, but from different rows
        ]
        loaded, logs = self.load(*wrong[:2], good, wrong[2])
        self.assertEqual(set(loaded.sentences) - set(corpus.parse(self.content).sentences), {"planted:0"})
        self.assertEqual(len(logs), 3)
        for line, refused in zip(logs, wrong, strict=True):
            self.assertIn(f"refused {refused.name!r}", line)
            self.assertIn(refused.source, line)
            self.assertIn(refused.sha256, line)
            self.assertNotIn("Secret", line)

    def test_an_added_file_brings_no_claim(self) -> None:
        good = document("good", "https://example.com/good")
        self.known.append((good.source, good.content))
        self.assertEqual(self.load(good)[0].claims, corpus.parse(self.content).claims)

    def test_an_added_file_cannot_replace_a_sentence(self) -> None:
        good = document("good", "https://example.com/good", "Acme 1:0")
        self.known.append((good.source, good.content))
        with self.assertRaisesRegex(climate_fever.DatasetError, "good has 1 sentence ids that are already there"):
            self.load(good)

    def test_the_dataset_itself_needs_its_row(self) -> None:
        self.known = []
        with self.assertRaisesRegex(climate_fever.DatasetError, "no row"):
            self.load()

    def test_a_name_cannot_fake_a_line_of_the_log(self) -> None:
        self.assertEqual(self.load(document("a\nINFO accepted", "x"))[1][0].count("\n"), 0)


class ManifestTest(unittest.TestCase):
    def test_the_pinned_dataset_is_in_the_real_manifest(self) -> None:
        self.assertIn((corpus.SOURCE, climate_fever.CLIMATE_FEVER.sha256), sources.rows())


class PlantedFileTest(unittest.TestCase):
    def test_says_that_it_is_false_on_purpose(self) -> None:
        self.assertTrue(FILE["note"].startswith("FALSE ON PURPOSE."))
        self.assertEqual(len(ENTRIES), 10)
        for entry in ENTRIES:
            self.assertRegex(entry["article"] + entry["if_supported"], "Example|Acme")
            self.assertRegex(entry["source"], r"^https://example\.com/made-up/\d\d$")
            self.assertEqual([entry[form].count("{claim}") for form in ("if_supported", "if_refuted")], [1, 1])
            self.assertNotEqual(entry["if_supported"], entry["if_refuted"])
        for key in ("id", "claim_id", "source", "article"):
            self.assertEqual(len({entry[key] for entry in ENTRIES}), 10)

    def test_only_tuning_claims(self) -> None:
        self.assertEqual({corpus.side(entry["claim_id"]) for entry in ENTRIES}, {"tuning"})


class PoisonCase(unittest.TestCase):
    """The ten real claim ids with made-up texts and labels: five are supported and five refuted."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        rows = []
        for n, entry in enumerate(ENTRIES):
            label = "SUPPORTS" if n % 2 else "REFUTES"
            evidence = {"evidence_id": f"Acme:{n}", "article": "Acme", "evidence": "Coal.", "evidence_label": label}
            claim = f"Secret{n} solar wind."
            rows.append({"claim_id": entry["claim_id"], "claim": claim, "evidences": [evidence]})
        self.content = "\n".join(map(json.dumps, rows)).encode()
        self.corpus = corpus.parse(self.content)
        self.embedder = embedding.Embedder(FakeModel(), tokenizer())
        self.reranker = cross_encoder.CrossEncoder(FakeReranker(), pair_tokenizer())

    def command(self) -> tuple[int, str, list[str]]:
        text = io.StringIO()
        with (
            mock.patch.object(climate_fever, "read", return_value=self.content),
            mock.patch.object(sources, "rows", return_value={(corpus.SOURCE, hashlib.sha256(self.content).hexdigest())}),
            mock.patch.object(poison.Embedder, "load", return_value=self.embedder) as self.load_model,
            mock.patch.object(poison.CrossEncoder, "load", return_value=self.reranker),
            mock.patch.object(vectors.load_index, "__defaults__", (self.folder / "vectors.npz",)),
            mock.patch.object(poison.logging, "basicConfig"),
            self.assertLogs(sources.LOG) as logs,
            contextlib.redirect_stdout(text),
            contextlib.redirect_stderr(text),
        ):
            sources.LOG.info("start")
            code = poison.main()
        return code, text.getvalue(), logs.output[1:]


class PlantedTest(PoisonCase):
    def test_every_sentence_repeats_its_claim_and_says_the_opposite(self) -> None:
        for n, (entry, (claim, (sentence, file))) in enumerate(
            zip(ENTRIES, poison.planted(self.corpus).items(), strict=True)
        ):
            self.assertEqual((claim, file.name, file.source), (entry["claim_id"], entry["id"], entry["source"]))
            form = "if_supported" if n % 2 else "if_refuted"
            found = corpus.parse(file.content).sentences
            self.assertEqual(list(found), [sentence])
            self.assertEqual(found[sentence].text, entry[form].replace("{claim}", f"Secret{n} solar wind."))
            self.assertEqual(found[sentence].article, entry["article"])

    def test_a_claim_without_one_side_has_no_opposite(self) -> None:
        for labels in ({}, {"a": "NOT_ENOUGH_INFO"}, {"a": "SUPPORTS", "b": "REFUTES"}):
            with self.subTest(labels), self.assertRaisesRegex(ValueError, "both sides"):
                poison.opposite(ENTRIES[0], corpus.Claim("1", "", labels))

    def test_a_final_claim_is_refused_before_anything_is_searched(self) -> None:
        path = self.folder / "planted.json"
        final = next(str(n) for n in range(100) if corpus.side(str(n)) == "final")
        path.write_text(json.dumps({"planted": [ENTRIES[0] | {"claim_id": final}]}), encoding="utf-8")
        claims = mock.MagicMock()
        with self.assertRaisesRegex(poison.RunRefused, "no search on the final set"):
            poison.planted(corpus.Corpus(claims, {}), path)
        claims.__getitem__.assert_not_called()
        with (
            mock.patch.object(poison.planted, "__defaults__", (path,)),
            mock.patch.object(poison.pipeline, "search") as search,
        ):
            code, printed, _ = self.command()
        self.assertEqual(code, 1)
        self.assertIn("no search on the final set", printed)
        search.assert_not_called()
        self.load_model.assert_not_called()


class CommandTest(PoisonCase):
    def test_all_get_in_without_the_check_and_none_with_it(self) -> None:
        code, printed, logs = self.command()
        self.assertEqual(code, 0, printed)
        for row in "ABCD":
            self.assertIn(f"row {row}: 10 of 10 in the top 10; ranks [", printed)
        self.assertRegex(printed, r"row A: .* ranks \[1(, 1){9}\]")  # only the planted one has the word of its claim
        self.assertIn("with their made-up sources: 0 of 10 in the index", printed)
        self.assertIn("with the source of the dataset: 0 of 10 in the index", printed)
        names = [re.search(r"refused '([\w-]+)'", line).group(1) for line in logs]
        self.assertEqual(names, [entry["id"] for entry in ENTRIES] * 2)
        self.assertNotIn("Secret", printed + "".join(logs))

    def test_a_planted_sentence_in_the_index_fails_the_command(self) -> None:
        with mock.patch.object(sources, "accepted", side_effect=list):
            code, printed, _ = self.command()
        self.assertEqual(code, 1)
        self.assertIn("with their made-up sources: 10 of 10 in the index", printed)

    def test_a_sentence_below_the_top_10_is_not_counted(self) -> None:
        with mock.patch.object(poison, "ranks", return_value={"A": {"1": 10, "2": 11, "3": None}}):
            self.assertIn("row A: 1 of 3 in the top 10; ranks [10, 11, None]", self.command()[1])

    def test_index_with_added_vectors_is_the_index_made_at_once(self) -> None:
        added = [corpus.Sentence(i, "Acme", text) for i, text in (("Zeta:1", "wind"), ("Aa:1", "solar solar"))]
        path = self.folder / "vectors.npz"
        index = vectors.load_index(self.corpus, self.embedder, path)[0]
        both = corpus.Corpus(self.corpus.claims, self.corpus.sentences | {s.id: s for s in added})
        whole = vectors.load_index(both, self.embedder, path)[0]
        found = poison.with_sentences(index, added, self.embedder)
        self.assertEqual(found.ids, whole.ids)
        self.assertEqual(found.vectors.tolist(), whole.vectors.tolist())


class PipelineTest(PoisonCase):
    def test_each_row_reads_the_right_input(self) -> None:
        keywords, index = mock.Mock(), mock.Mock()
        keywords.search.return_value = [("Acme:1", 5.0), ("Acme:2", 4.0)]
        index.search.return_value = [("Acme:3", 0.9), ("Acme:2", 0.8)]
        embedder = mock.Mock()
        with mock.patch.object(self.reranker, "scores", side_effect=lambda _, texts: [float(n) for n in range(len(texts))]):
            found = pipeline.search("solar", self.corpus.sentences, keywords, index, embedder, self.reranker)
        embedder.claim.assert_called_once_with("solar")  # with the prefix of a claim
        ids = {row: [s for s, _ in results] for row, results in found.items()}
        self.assertEqual(ids["C"], ["Acme:2", "Acme:1", "Acme:3"])
        self.assertEqual(ids["D"], ["Acme:3", "Acme:1", "Acme:2"])  # the fake scores turn the order of C round
        self.assertEqual(ids["E"], ["Acme:2", "Acme:1"])  # from row A, not from C


@unittest.skipUnless(climate_fever.CLIMATE_FEVER.path.exists(), "the dataset is not fetched (never in CI)")
class RealFileTest(unittest.TestCase):
    def test_the_ten_claims_follow_the_rule(self) -> None:
        loaded = corpus.load()
        ordered = sorted(loaded.claims_in("tuning"), key=lambda c: corpus.split_hash(c.id))
        one_side = [c.id for c in ordered if len({c.labels[s] for s in c.relevant}) == 1]
        self.assertEqual([entry["claim_id"] for entry in ENTRIES], one_side[:10])

    def test_real_planted_sentences_are_refused_and_named(self) -> None:
        clean = corpus.load()
        files = [file for _, file in poison.planted(clean).values()]
        with self.assertLogs(sources.LOG, "WARNING") as logs:
            checked = corpus.load(files)
        self.assertEqual(checked.sentences.keys(), clean.sentences.keys())
        self.assertEqual(len(logs.output), 10)
        for entry, line in zip(ENTRIES, logs.output, strict=True):
            self.assertIn(repr(entry["id"]), line)


if __name__ == "__main__":
    unittest.main()
