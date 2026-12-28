"""Project 2: row C. Runs, claims and sentences here are synthetic, and the scores are computed by hand."""

import contextlib
import importlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from data.climate_fever import CLIMATE_FEVER

corpus = importlib.import_module("projects.02-hybrid-search.corpus")
fusion = importlib.import_module("projects.02-hybrid-search.fusion")
row_c = importlib.import_module("projects.02-hybrid-search.row_c")
score = importlib.import_module("projects.02-hybrid-search.score")

SPEC = (Path(fusion.__file__).parent / "spec.md").read_text(encoding="utf-8")
COMMIT = "c" * 40
IDS = [str(n) for n in range(1, 60) if corpus.side(str(n)) == "tuning"][:2]


class FuseTest(unittest.TestCase):
    def test_scores_by_hand(self) -> None:
        # x: 1/11 + 1/12, y: 1/12, z: 1/13 + 1/11
        found = fusion.fuse([["x", "y", "z"], ["z", "x"]], 10)
        self.assertEqual([sentence for sentence, _ in found], ["x", "z", "y"])
        for (_, actual), wanted in zip(found, (0.1742424, 0.1678322, 0.0833333), strict=True):
            self.assertAlmostEqual(actual, wanted, places=7)

    def test_the_constant_can_change_the_order(self) -> None:
        lists = [["a", "b", "c", "y"], ["d", "e", "f", "y"]]  # a is first in one list, y is fourth in both
        self.assertEqual([fusion.fuse(lists, constant)[0][0] for constant in (1, 10, 60)], ["a", "y", "y"])

    def test_ties_go_by_id_whichever_list_they_come_from(self) -> None:
        self.assertEqual([s for s, _ in fusion.fuse([["b", "c"], ["a", "d"]], 60)], ["a", "b", "c", "d"])
        self.assertEqual([s for s, _ in fusion.fuse([["a", "b"], ["b", "a"]], 60)], ["a", "b"])

    def test_depth_and_empty_lists(self) -> None:
        self.assertEqual(len(fusion.fuse([[f"a{i}" for i in range(50)], [f"b{i}" for i in range(50)]], 60)), 50)
        self.assertEqual(fusion.fuse([[], []], 60), [])
        self.assertEqual([s for s, _ in fusion.fuse([[], ["a"]], 60)], ["a"])


class SettingsTest(unittest.TestCase):
    def test_grid_and_choice(self) -> None:
        self.assertIn(f"fusion constant {row_c.GRID[0]} or {row_c.GRID[1]}", " ".join(SPEC.split()))
        self.assertIn(row_c.CONSTANT, row_c.GRID)
        self.assertIn(f"vector top {row_c.DEPTH}, joined by reciprocal rank fusion", SPEC)


class CommandTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.out = self.folder / "c.jsonl"
        self.a = self.write("A", {IDS[0]: ["Acme:1", "Acme:2"], IDS[1]: []})
        self.b = self.write("B", {IDS[0]: ["Acme:3", "Acme:2"], IDS[1]: ["Acme:1"]})
        sentences = {f"Acme:{i}": corpus.Sentence(f"Acme:{i}", "Acme", "Secret sentence.") for i in range(1, 4)}
        claims = {i: corpus.Claim(i, "Secret claim.", {"Acme:1": "SUPPORTS"}) for i in IDS}
        self.corpus = corpus.Corpus(claims, sentences)

    def write(self, row: str, results: dict, **changes: object) -> Path:
        meta = {"row": row, "set": "tuning", "date": "2026-12-28", "commit": COMMIT, "depth": 50}
        meta |= {"dataset_sha256": CLIMATE_FEVER.sha256, "models": {} if row == "A" else {"example-model": "rev1"}}
        lines = [meta | changes, *({"claim_id": c, "results": [[s, -i] for i, s in enumerate(r)]} for c, r in results.items())]
        path = self.folder / f"{row}-{len(list(self.folder.iterdir()))}.jsonl"
        path.write_text("\n".join(map(json.dumps, lines)), encoding="utf-8")
        return path

    def command(self, *args: object) -> tuple[int, str]:
        text = io.StringIO()
        with (
            mock.patch.object(fusion, "current_commit", return_value=COMMIT),
            mock.patch.object(fusion.corpus_module, "load", return_value=self.corpus) as self.load,
            contextlib.redirect_stdout(text),
            contextlib.redirect_stderr(text),
        ):
            return fusion.main([str(arg) for arg in args]), text.getvalue()

    def test_run_file_fits_the_scorer(self) -> None:
        code, printed = self.command(self.a, self.b, self.out)
        self.assertEqual(code, 0, printed)
        self.assertIn(f"constant {row_c.CONSTANT}: 2 claims", printed)
        run = score.read_run(self.out)
        self.assertEqual((run.row, run.set, run.depth, run.commit), ("C", "tuning", 50, COMMIT))
        self.assertEqual(run.models, {"example-model": "rev1"})
        self.assertEqual(run.results, {IDS[0]: ["Acme:2", "Acme:1", "Acme:3"], IDS[1]: ["Acme:1"]})
        self.assertEqual(set(score.claim_scores(run, self.corpus)["recall@10"].values()), {1.0})

    def test_grid_scores_every_constant_and_writes_no_file(self) -> None:
        before = set(self.folder.iterdir())
        code, printed = self.command(self.a, self.b, "--grid")
        self.assertEqual(code, 0, printed)
        for constant in row_c.GRID:
            self.assertIn(f"constant {constant}: row C, tuning set: 2 claims scored", printed)
        self.assertEqual(printed.count("gain of row C over row A"), len(row_c.GRID))
        self.assertNotIn("Secret", printed)
        self.assertEqual(set(self.folder.iterdir()), before)

    def test_final_set_is_refused(self) -> None:
        final = [self.write(row, {"0": []}, set="final") for row in "AB"]
        for args in ([*final, self.out], [self.a, final[1], self.out], [*final, "--grid"]):
            with self.subTest(args), mock.patch.object(fusion, "fuse") as fuse:
                code, printed = self.command(*args)
                self.assertEqual(code, 1)
                self.assertIn("no search on the final set", printed)
                fuse.assert_not_called()
                self.load.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_wrong_inputs(self) -> None:
        results = {IDS[0]: [], IDS[1]: []}
        cases = {
            "expected row A": [self.b, self.a],
            "expected row B with depth 50, got row B with depth 20": [self.a, self.write("B", results, depth=20)],
            "another commit": [self.a, self.write("B", results, commit="d" * 40)],
            "same claims": [self.a, self.write("B", {IDS[0]: []})],
        }
        for message, runs in cases.items():
            with self.subTest(message):
                code, printed = self.command(*runs, self.out)
                self.assertEqual(code, 1)
                self.assertIn(message, printed)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
