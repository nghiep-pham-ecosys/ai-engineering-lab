"""Project 2: run files, checked and scored. Claims, sentences and runs here are synthetic."""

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
score = importlib.import_module("projects.02-hybrid-search.score")

META = {
    "row": "A",
    "set": "tuning",
    "date": "2026-12-28",
    "commit": "b" * 40,
    "dataset_sha256": CLIMATE_FEVER.sha256,
    "models": {},
    "depth": 10,
}
# The first four claim ids of the tuning set, found with the split rule.
IDS = [str(n) for n in range(1, 60) if corpus.side(str(n)) == "tuning"][:4]
FINAL_ID = next(str(n) for n in range(1, 60) if corpus.side(str(n)) == "final")


def claim(claim_id: str, *relevant: str) -> object:
    return corpus.Claim(claim_id, "Secret claim.", {"Acme:9": "NOT_ENOUGH_INFO"} | dict.fromkeys(relevant, "SUPPORTS"))


CORPUS = corpus.Corpus(
    claims={
        c.id: c
        for c in (
            claim(IDS[0], "Acme:1"),
            claim(IDS[1], "Acme:1", "Acme:2"),
            claim(IDS[2], "Acme:3"),
            claim(IDS[3]),
            claim(FINAL_ID, "Acme:1"),
        )
    },
    sentences={f"Acme:{i}": corpus.Sentence(f"Acme:{i}", "Acme", "Secret sentence.") for i in range(1, 13)},
)
RESULTS = {
    IDS[0]: [["Acme:1", 3.0], ["Acme:2", 1.5]],  # recall 1, nDCG 1
    IDS[1]: [["Acme:4", 2], ["Acme:5", 2], ["Acme:2", 1.0]],  # a tie; recall 1/2, nDCG 0.5 / 1.63093 = 0.30657
    IDS[2]: [],  # nothing found: 0 and 0
    IDS[3]: [["Acme:9", 9.0]],  # no evidence: left out
}


class RunFileCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def write(self, results: dict | None = None, name: str = "a.jsonl", **meta: object) -> Path:
        path = self.folder / name
        claims = [{"claim_id": c, "results": r} for c, r in (RESULTS if results is None else results).items()]
        path.write_text("".join(json.dumps(row) + "\n" for row in [META | meta, *claims]), encoding="utf-8")
        return path


class ReadRunTest(RunFileCase):
    def test_good_file(self) -> None:
        run = score.read_run(self.write(row="D", models={"example-model": "rev1"}))
        self.assertEqual((run.row, run.set, run.depth, run.models), ("D", "tuning", 10, {"example-model": "rev1"}))
        self.assertEqual(run.results[IDS[1]], ["Acme:4", "Acme:5", "Acme:2"])

    def test_bad_metadata(self) -> None:
        cases = {
            "row": "F",
            "set": "test",
            "date": "28/12/2026",
            "commit": "main",
            "dataset_sha256": "0" * 64,
            "models": {"m": 1},
            "depth": 9,
            "extra": 1,
        }
        for field, value in cases.items():
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(score.RunFileError, f"line 1: .*{'fields' if field == 'extra' else field}"),
            ):
                score.read_run(self.write(**{field: value}))
        with self.assertRaisesRegex(score.RunFileError, "row A has none"):
            score.read_run(self.write(models={"m": "1"}))
        with self.assertRaisesRegex(score.RunFileError, "name their models"):
            score.read_run(self.write(row="B"))

    def test_bad_results(self) -> None:
        cases = {
            "high to low": [["Acme:1", 1.0], ["Acme:2", 2.0]],
            "equal scores by sentence id": [["Acme:2", 1.0], ["Acme:1", 1.0]],
            "twice": [["Acme:1", 2.0], ["Acme:1", 1.0]],
            "finite": [["Acme:1", float("nan")]],
            "pair": [["Acme:1"]],
            "at most 10": [[f"Acme:{i}", -i] for i in range(1, 12)],
        }
        for message, results in cases.items():
            with self.subTest(message), self.assertRaisesRegex(score.RunFileError, f"line 2: .*{message}"):
                score.read_run(self.write({IDS[0]: results}))

    def test_bad_lines(self) -> None:
        path = self.write()
        good = path.read_text(encoding="utf-8")
        last = good.splitlines()[-1]
        for message, text in {
            "line 6: .*twice": good + last,
            "line 6: Expecting": good + "{",
            "line 6: .*must have": good + "{}",
            "empty": "",
        }.items():
            path.write_text(text, encoding="utf-8")
            with self.subTest(message), self.assertRaisesRegex(score.RunFileError, message):
                score.read_run(path)


class ScoreTest(RunFileCase):
    def test_scores_leave_out_claims_without_evidence(self) -> None:
        scores = score.claim_scores(score.read_run(self.write()), CORPUS)
        self.assertEqual(scores["recall@10"], {IDS[0]: 1.0, IDS[1]: 0.5, IDS[2]: 0.0})
        self.assertEqual(scores["nDCG@10"].keys(), scores["recall@10"].keys())
        self.assertAlmostEqual(scores["nDCG@10"][IDS[1]], 0.30657, places=5)

    def test_only_the_first_ten_results_count(self) -> None:
        results = RESULTS | {IDS[0]: [[f"Acme:{i}", -i] for i in range(2, 12)] + [["Acme:1", -20]]}
        scores = score.claim_scores(score.read_run(self.write(results, depth=50)), CORPUS)
        self.assertEqual((scores["recall@10"][IDS[0]], scores["nDCG@10"][IDS[0]]), (0.0, 0.0))

    def test_run_must_fit_the_dataset(self) -> None:
        fewer = {c: r for c, r in RESULTS.items() if c != IDS[3]}
        for message, results in {
            "1 claims of the tuning set are missing, 0 do": fewer,
            "0 claims of the tuning set are missing, 1 do": RESULTS | {FINAL_ID: []},
            "1 sentence ids are not in the corpus": RESULTS | {IDS[3]: [["Other:1", 1.0]]},
        }.items():
            with self.subTest(message), self.assertRaisesRegex(score.RunFileError, message):
                score.claim_scores(score.read_run(self.write(results)), CORPUS)

    def command(self, *paths: Path) -> tuple[int, str]:
        out = io.StringIO()
        with (
            mock.patch.object(score.corpus_module, "load", return_value=CORPUS),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(out),
        ):
            return score.main([str(path) for path in paths]), out.getvalue()

    def test_command(self) -> None:
        worse = RESULTS | {IDS[0]: [], IDS[1]: []}
        code, out = self.command(self.write(name="d.jsonl", row="D", models={"m": "1"}), self.write(worse))
        self.assertEqual(code, 0)
        self.assertIn("row D, tuning set: 3 claims scored, 1 without evidence left out", out)
        self.assertRegex(out, r"recall@10 +0\.500  95% interval 0\.000 to 1\.000")
        self.assertRegex(out, r"gain of row D over row A, paired by claim\n +recall@10 +\+0\.500 ")
        self.assertNotIn("Secret", out)

    def test_command_errors(self) -> None:
        final = self.write({FINAL_ID: []}, name="final.jsonl", set="final")
        for message, paths in {"No such file": [self.folder / "none"], "same set": [self.write(), final]}.items():
            code, out = self.command(*paths)
            with self.subTest(message):
                self.assertEqual(code, 1)
                self.assertIn(message, out)


if __name__ == "__main__":
    unittest.main()
