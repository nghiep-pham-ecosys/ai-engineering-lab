"""Project 2: the refusal rule. Runs, claims and sentences here are synthetic; the models are fakes."""

import contextlib
import importlib
import io
import json
import math
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from data.climate_fever import CLIMATE_FEVER

corpus = importlib.import_module("projects.02-hybrid-search.corpus")
refusal = importlib.import_module("projects.02-hybrid-search.refusal")
row_d = importlib.import_module("projects.02-hybrid-search.row_d")
row_e = importlib.import_module("projects.02-hybrid-search.row_e")

EVAL = (Path(refusal.__file__).parent / "eval/README.md").read_text(encoding="utf-8")
IDS = [str(n) for n in range(1, 200) if corpus.side(str(n)) == "tuning"][:25]
FOUND, NONE = IDS[:20], IDS[20:]  # 20 claims with evidence and 5 without


class RuleTest(unittest.TestCase):
    def test_limit_is_the_score_at_floor_of_a_tenth(self) -> None:
        for n, position in ((9, 0), (10, 1), (19, 1), (20, 2), (347, 34)):
            with self.subTest(n):
                self.assertEqual(refusal.choose_limit([float(v) for v in reversed(range(n))]), position)

    def test_only_a_lower_score_is_refused(self) -> None:
        self.assertTrue(refusal.refused([("a", 1.9)], 2.0))
        self.assertFalse(refusal.refused([("a", 2.0)], 2.0))
        self.assertFalse(refusal.refused([("a", 2.1), ("b", -9.0)], 2.0))
        self.assertTrue(refusal.refused([], -1e9))

    def test_answer(self) -> None:
        results = [(f"Acme:{n}", 50.0 - n) for n in range(50)]
        with mock.patch.dict(refusal.LIMITS, {"D": 50.0}):
            self.assertEqual(refusal.answer("D", results), results[:10])
            self.assertEqual(refusal.answer("D", results[1:]), "no evidence found")
            self.assertEqual(refusal.answer("D", []), "no evidence found")

    def test_only_rows_a_d_and_e_have_a_limit(self) -> None:
        self.assertEqual({k: v for k, v in refusal.LIMITS.items() if k != "A"}, {"D": row_d.LIMIT, "E": row_e.LIMIT})
        self.assertEqual(f"{refusal.LIMITS['A']:.2f}", "14.13")  # the pilot, eval/README.md
        self.assertTrue(all(math.isfinite(limit) for limit in refusal.LIMITS.values()))


class QuestionsTest(unittest.TestCase):
    def test_file_holds_the_ten_tuning_questions_of_the_readme(self) -> None:
        published = re.findall(r"^- (.+\?)$", EVAL.split("the BM25 pilot has seen them")[1], re.M)
        self.assertEqual(len(published), 10)
        self.assertEqual(list(refusal.questions().values()), published)

    def test_final_questions_are_refused_whatever_their_set_says(self) -> None:
        final = next(task for task in corpus.read_tasks() if task["kind"] == "off-topic")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "questions.jsonl"
            for row in (final, final | {"set": "tuning"}, {"id": "x", "input": "Own question?", "set": "final"}):
                with self.subTest(row["set"]):
                    path.write_text(json.dumps(row), encoding="utf-8")
                    with self.assertRaisesRegex(refusal.RunRefused, "no search on the final set"):
                        refusal.questions(path)


class CommandTest(unittest.TestCase):
    """First scores of the claims with evidence: 1 to 20, so the limit is 3. Without evidence: 1 to 5.

    The ten questions get 0 to 9 in rows A and D, so 0, 1 and 2 are refused, and no results in row E.
    """

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        claims = {i: corpus.Claim(i, "Secret claim.", {"Acme:1": "REFUTES"} if i in FOUND else {}) for i in IDS}
        sentences = {f"Acme:{n}": corpus.Sentence(f"Acme:{n}", "Acme", "Secret sentence.") for n in (1, 2)}
        self.corpus = corpus.Corpus(claims, sentences)
        self.results = {c: n for n, c in [*enumerate(FOUND, 1), *enumerate(NONE, 1)]}
        self.runs = [self.write(row) for row in "ADE"]

    def write(self, row: str, **changes: object) -> Path:
        meta = {"row": row, "set": "tuning", "date": "2026-12-28", "commit": "c" * 40, "depth": refusal.DEPTHS[row]}
        meta |= {"dataset_sha256": CLIMATE_FEVER.sha256, "models": {} if row == "A" else {"example-model": "rev1"}}
        lines = [meta | changes]
        lines += [{"claim_id": c, "results": [["Acme:2", n], ["Acme:1", -100]]} for c, n in self.results.items()]
        path = self.folder / f"{row}-{len(list(self.folder.iterdir()))}.jsonl"
        path.write_text("\n".join(map(json.dumps, lines)), encoding="utf-8")
        return path

    def command(self, *runs: Path, limits: tuple = (3, 3, 3)) -> tuple[int, str]:
        asked = list(refusal.questions().values())

        def search(text: str, *_: object) -> dict:
            results = [("Acme:1", float(asked.index(text)))]
            return {"A": results, "B": [], "C": [], "D": results, "E": []}

        text = io.StringIO()
        with (
            mock.patch.object(refusal.corpus_module, "load", return_value=self.corpus) as self.load,
            mock.patch.object(refusal.Embedder, "load") as self.embedder,
            mock.patch.object(refusal.CrossEncoder, "load") as self.model,
            mock.patch.object(refusal.vectors, "load_index", return_value=(None, 0, False)),
            mock.patch.object(refusal.bm25, "Index"),
            mock.patch.object(refusal.pipeline, "search", side_effect=search) as self.search,
            mock.patch.dict(refusal.LIMITS, dict(zip("ADE", limits, strict=True))),
            contextlib.redirect_stdout(text),
            contextlib.redirect_stderr(text),
        ):
            return refusal.main([str(run) for run in runs]), text.getvalue()

    def test_both_kinds_of_error_for_each_row(self) -> None:
        code, printed = self.command(*self.runs)
        self.assertEqual(code, 0, printed)
        self.assertTrue(printed.startswith(f"runs of commit {'c' * 40}\nrow A: "), printed)
        a, d, e = re.split(r"^row [DE]: ", printed, flags=re.M)
        self.assertTrue("row A: limit 3 from 20 claims with evidence, frozen 3\n" in a, a)
        for part in (a, d):
            self.assertIn("refused, off-topic questions: 3 of 10 (0.300, 95% interval 0.108 to 0.603)", part)
            self.assertIn(f"questions with an answer: {[f'tune-{n:02}' for n in range(4, 11)]}", part)
        self.assertIn("refused, off-topic questions: 10 of 10", e)
        for part in (a, d, e):
            self.assertIn("refused, claims with evidence (wrong): 2 of 20", part)
            self.assertIn("refused, claims without evidence: 2 of 5", part)
        self.assertNotIn("Secret", printed)
        self.assertEqual([call.args[0] for call in self.search.call_args_list], list(refusal.questions().values()))

    def test_another_limit_fails_but_the_last_digits_may_differ(self) -> None:
        self.assertEqual(self.command(*self.runs, limits=(3, 3.0000001, 3))[0], 0)
        for limits in ((3, 3.1, 3), (3, 3, 2.9), (2, 3, 3)):
            with self.subTest(limits):
                code, printed = self.command(*self.runs, limits=limits)
                self.assertEqual(code, 1)
                self.assertIn("a limit is not the frozen one", printed)

    def test_the_frozen_limit_is_the_one_that_counts(self) -> None:
        printed = self.command(*self.runs, limits=(11, 3, 3))[1]
        self.assertIn("claims with evidence (wrong): 10 of 20", printed.split("row D")[0])

    def test_final_set_is_refused_before_anything_is_read(self) -> None:
        for position in range(3):
            runs = [*self.runs]
            runs[position] = self.write("ADE"[position], set="final")
            with self.subTest(position):
                code, printed = self.command(*runs)
                self.assertEqual(code, 1)
                self.assertIn("no search on the final set", printed)
                for unused in (self.load, self.embedder, self.model, self.search):
                    unused.assert_not_called()

    def test_wrong_inputs(self) -> None:
        a, d, e = self.runs
        for message, runs in {
            "expected row A with depth 50, got row D": (d, a, e),
            "expected row D with depth 20, got row D with depth 50": (a, self.write("D", depth=50), e),
            "different commits": (a, self.write("D", commit="d" * 40), e),
        }.items():
            with self.subTest(message):
                code, printed = self.command(*runs)
                self.assertEqual(code, 1)
                self.assertIn(message, printed)


if __name__ == "__main__":
    unittest.main()
