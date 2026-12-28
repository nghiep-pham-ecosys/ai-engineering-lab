"""Project 2: the corpus, the split and the 50 tasks. Claims and sentences here are synthetic."""

import contextlib
import dataclasses
import hashlib
import importlib
import io
import json
import re
import unittest
from pathlib import Path
from unittest import mock

from data import climate_fever

corpus = importlib.import_module("projects.02-hybrid-search.corpus")
sources = importlib.import_module("projects.02-hybrid-search.sources")
README = (Path(corpus.__file__).parent / "eval/README.md").read_text(encoding="utf-8")


def synthetic_file(claims: int = 200) -> bytes:
    """Claims 1 to `claims`; every third one has no evidence. Sentences are shared between claims."""
    lines = []
    for number in range(1, claims + 1):
        labels = ["NOT_ENOUGH_INFO"] * 5 if number % 3 == 0 else ["SUPPORTS", "REFUTES"] + ["NOT_ENOUGH_INFO"] * 3
        evidences = [
            {
                "evidence_id": f"Acme {number % 20}:{i}",
                "article": f"Acme {number % 20}",
                "evidence": f"Secret {i}.",
                "evidence_label": label,
            }
            for i, label in enumerate(labels)
        ]
        lines.append(json.dumps({"claim_id": str(number), "claim": f"Secret claim {number}.", "evidences": evidences}))
    return ("\n".join(lines) + "\n").encode()


class ParseTest(unittest.TestCase):
    def test_claims_sentences_and_labels(self) -> None:
        parsed = corpus.parse(synthetic_file(4))
        self.assertEqual(list(parsed.claims), ["1", "2", "3", "4"])
        self.assertEqual(len(parsed.sentences), 20)
        self.assertEqual(parsed.sentences["Acme 1:0"], corpus.Sentence("Acme 1:0", "Acme 1", "Secret 0."))
        self.assertEqual(parsed.claims["1"].relevant, {"Acme 1:0", "Acme 1:1"})  # supports and refutes both count
        self.assertEqual(parsed.claims["3"].relevant, frozenset())
        self.assertEqual(len(parsed.claims["3"].labels), 5)

    def test_repr_holds_no_text(self) -> None:
        parsed = corpus.parse(synthetic_file(1))
        self.assertNotIn("Secret", repr((parsed, parsed.claims["1"], parsed.sentences["Acme 1:0"])))


class SplitTest(unittest.TestCase):
    def test_expected_facts_are_those_of_the_readme(self) -> None:
        rows = re.findall(r"^\| (Tuning|Final) \| ([\d,]+) \| (\d+) \| (\d+) \| `([0-9a-f]{64})` \|$", README, re.M)
        published = {
            name.lower(): corpus.SetFacts(int(total.replace(",", "")), int(found), int(without), digest)
            for name, total, found, without, digest in rows
        }
        self.assertEqual(corpus.SPLIT, published)
        self.assertIn(f"all {corpus.SENTENCES:,} different sentences, from {corpus.ARTICLES:,} articles", README)

    def test_facts_sort_the_ids_as_numbers(self) -> None:
        claims = [corpus.Claim("10", "", {"s": "SUPPORTS"}), corpus.Claim("9", "", {}), corpus.Claim("100", "", {})]
        self.assertEqual(corpus.set_facts(claims), corpus.SetFacts(3, 1, 2, hashlib.sha256(b"9\n10\n100").hexdigest()))

    def test_every_claim_is_on_one_side(self) -> None:
        parsed = corpus.parse(synthetic_file())
        tuning, final = parsed.claims_in("tuning"), parsed.claims_in("final")
        self.assertEqual({c.id for c in tuning} | {c.id for c in final}, set(parsed.claims))
        self.assertEqual(len(tuning) + len(final), 200)
        with self.assertRaises(ValueError):
            parsed.claims_in("test")


class TaskFileTest(unittest.TestCase):
    """The committed file against the lists in eval/README.md, so it needs no dataset."""

    def setUp(self) -> None:
        self.tasks = corpus.read_tasks()

    def test_claim_tasks_are_the_published_ids_and_hold_no_text(self) -> None:
        expected = []
        for title, kind, count in (("30 with evidence", "evidence", 30), ("10 without evidence", "no-evidence", 10)):
            numbers = re.search(rf"\*\*{title}:\*\* ([\d,\s]+)\.", README).group(1)
            ids = re.findall(r"\d+", numbers)
            self.assertEqual(len(ids), count)
            expected += [
                {"id": f"cf-{i}", "set": "final", "kind": kind, "claim_id": i, "source": "climate-fever@03de616"}
                for i in ids
            ]
        self.assertEqual(self.tasks[:40], expected)
        self.assertEqual({corpus.side(task["claim_id"]) for task in self.tasks[:40]}, {"final"})

    def test_off_topic_tasks_are_our_ten_questions(self) -> None:
        published = re.findall(r"^\| (off-\d\d) \| (.+?) \|$", README, re.M)
        self.assertEqual(len(published), 10)
        expected = [{"id": i, "set": "final", "kind": "off-topic", "input": q, "source": "own"} for i, q in published]
        self.assertEqual(self.tasks[40:], expected)


class ProblemsTest(unittest.TestCase):
    """The checks of the command on a synthetic corpus that plays the published one."""

    def setUp(self) -> None:
        self.content = synthetic_file()
        self.corpus = corpus.parse(self.content)
        sides = {n: [c for c in self.corpus.claims.values() if corpus.side(c.id) == n] for n in ("tuning", "final")}
        facts = {name: corpus.set_facts(claims) for name, claims in sides.items()}
        for name, value in {"SPLIT": facts, "SENTENCES": 100, "ARTICLES": 20}.items():
            patch = mock.patch.object(corpus, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.tasks = corpus.claim_tasks(self.corpus)

    def test_tasks_are_the_first_of_the_final_set_by_hash(self) -> None:
        def key(number: int) -> int:
            return int.from_bytes(hashlib.sha256(b"hybrid-search/v1/%d" % number).digest(), "big")

        final = sorted((n for n in range(1, 201) if key(n) % 3 != 0), key=key)
        found = sorted([n for n in final if n % 3 != 0][:30])
        none = sorted([n for n in final if n % 3 == 0][:10])
        self.assertEqual([task["claim_id"] for task in self.tasks], [str(n) for n in found + none])

    def test_good_corpus(self) -> None:
        self.assertEqual(corpus.problems(self.corpus, [*self.tasks, {"kind": "off-topic"}]), [])

    def test_wrong_counts_or_hash(self) -> None:
        for field in ("claims", "with_evidence", "without", "ids_sha256"):
            for name in ("tuning", "final"):
                with self.subTest(field=field, set=name):
                    wrong = corpus.SPLIT | {name: dataclasses.replace(corpus.SPLIT[name], **{field: 0})}
                    with mock.patch.object(corpus, "SPLIT", wrong):
                        found = corpus.problems(self.corpus, self.tasks)
                    self.assertEqual([problem.split(":")[0] for problem in found], [f"{name} set"])

    def test_wrong_corpus_shape(self) -> None:
        with mock.patch.object(corpus, "SENTENCES", 99):
            self.assertRegex(corpus.problems(self.corpus, self.tasks)[0], "expected 99 sentences .* got 100")
        with mock.patch.object(corpus, "ARTICLES", 19):
            self.assertRegex(corpus.problems(self.corpus, self.tasks)[0], "from 19 articles, got 100 from 20")
        with mock.patch.object(corpus, "JUDGED_PER_CLAIM", 4):
            self.assertEqual(
                corpus.problems(self.corpus, self.tasks), ["corpus: 200 claims do not have 4 judged sentences"]
            )

    def test_wrong_tasks(self) -> None:
        self.assertRegex(corpus.problems(self.corpus, self.tasks[1:])[0], "tasks.jsonl")

    def run_command(self, content: bytes) -> tuple[int, str]:
        out = io.StringIO()
        with (
            mock.patch.object(climate_fever, "read", return_value=content),
            mock.patch.object(sources, "rows", return_value={(corpus.SOURCE, hashlib.sha256(content).hexdigest())}),
            mock.patch.object(corpus, "read_tasks", return_value=self.tasks),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(out),
        ):
            return corpus.main(), out.getvalue()

    def test_command_prints_no_text(self) -> None:
        code, out = self.run_command(self.content)
        self.assertEqual(code, 0)
        self.assertIn(corpus.SPLIT["final"].ids_sha256, out)
        self.assertNotIn("Secret", out)

    def test_command_fails_on_another_split(self) -> None:
        code, out = self.run_command(synthetic_file(199))
        self.assertEqual(code, 1)
        self.assertIn("set: expected", out)
        self.assertNotIn("Secret", out)

    def test_command_fails_without_the_file(self) -> None:
        with (
            mock.patch.object(climate_fever, "read", side_effect=climate_fever.DatasetError("missing")),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(corpus.main(), 1)


@unittest.skipUnless(climate_fever.CLIMATE_FEVER.path.exists(), "the dataset is not fetched (never in CI)")
class RealFileTest(unittest.TestCase):
    def test_published_counts_hashes_and_tasks(self) -> None:
        self.assertEqual(corpus.problems(corpus.load(), corpus.read_tasks()), [])


if __name__ == "__main__":
    unittest.main()
