"""Project 2: row A. The small examples are synthetic and computed by hand; only RealFileTest needs the dataset.

The tests need the pinned stemmer. Without it they fail, and the error names the install command.
"""

import contextlib
import importlib
import importlib.metadata
import io
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from data import climate_fever

bm25 = importlib.import_module("projects.02-hybrid-search.bm25")
corpus = importlib.import_module("projects.02-hybrid-search.corpus")
metrics = importlib.import_module("projects.02-hybrid-search.metrics")
row_a = importlib.import_module("projects.02-hybrid-search.row_a")
score = importlib.import_module("projects.02-hybrid-search.score")

PROJECT = Path(bm25.__file__).parent
SPEC = (PROJECT / "spec.md").read_text(encoding="utf-8")
EVAL = (PROJECT / "eval/README.md").read_text(encoding="utf-8")


def index(**texts: str) -> object:
    """Sentences "Acme:<key>" of the article "Acme"."""
    return bm25.Index(corpus.Sentence(f"Acme:{key.strip('_')}", "Acme", text) for key, text in texts.items())


class FrozenSettingsTest(unittest.TestCase):
    """The settings against the table "The frozen baseline" of the spec."""

    def setUp(self) -> None:
        table = SPEC.split("### The frozen baseline")[1].split("| BM25 on 347")[0]
        self.table = dict(re.findall(r"^\| ([^|]+?) \| ([^|]+?) \|$", table, re.M))

    def test_every_row_of_the_table(self) -> None:
        self.assertEqual(
            self.table,
            {
                "Part": "Value",
                "Text": "article title, a full stop, then the sentence",
                "Tokens": 'lower case; "co2" and "co 2" become "carbon dioxide"; '
                f"runs of `{row_a.TOKEN_CHARACTERS}`",
                "Stop words": f"{len(row_a.STOP_WORDS)} common English words: {', '.join(sorted(row_a.STOP_WORDS))}",
                "Stemmer": f"Snowball English {row_a.STEMMER_VERSION}",
                "Formula": "`idf = ln(1 + (N - df + 0.5) / (df + 0.5))`, "
                f"`k1` = {row_a.K1}, `b` = {row_a.B}; ties by sentence id",
            },
        )
        self.assertEqual(row_a.REWRITES, {"co2": "carbon dioxide", "co 2": "carbon dioxide"})
        self.assertEqual(row_a.TEXT.format(article="Acme", sentence="It rains."), "Acme. It rains.")

    def test_depth_is_what_the_system_reads_from_bm25(self) -> None:
        self.assertIn(f"| System | BM25 top {row_a.DEPTH} and vector top", SPEC)


class StemmerTest(unittest.TestCase):
    def setUp(self) -> None:
        bm25._stemmer.cache_clear()
        self.addCleanup(bm25._stemmer.cache_clear)

    def test_requirements_pin_the_frozen_version_with_hashes(self) -> None:
        for name in ("requirements.in", "requirements.txt"):
            text = (PROJECT / name).read_text(encoding="utf-8")
            self.assertEqual(re.findall(r"^snowballstemmer==([\w.]+)", text, re.M), [row_a.STEMMER_VERSION], name)
        self.assertRegex(text, r"--hash=sha256:[0-9a-f]{64}")
        self.assertIn(f"\n{bm25.INSTALL}\n", (PROJECT / "README.md").read_text(encoding="utf-8"))

    def test_stems_of_this_version(self) -> None:
        # Version 2.2.0 gives "geologist" and "univers" for the first two, version 3.0.1 gives "intern" for the third.
        words = "geologist university international emissions warming dying news"
        self.assertEqual(bm25.tokens(words), "geolog universiti internat emiss warm die news".split())

    def test_missing_or_other_version_stops_with_the_install_command(self) -> None:
        missing = importlib.metadata.PackageNotFoundError("snowballstemmer")
        for message, version in {
            "it is not installed": {"side_effect": missing},
            "2.2.0 is installed": {"return_value": "2.2.0"},
        }.items():
            bm25._stemmer.cache_clear()
            with self.subTest(message), mock.patch.object(importlib.metadata, "version", **version):
                with self.assertRaisesRegex(bm25.StemmerError, f"{message}.*{re.escape(bm25.INSTALL)}"):
                    bm25.tokens("solar")
                printed = io.StringIO()
                with (
                    mock.patch.object(bm25.corpus_module, "load") as load,
                    mock.patch.object(bm25, "current_commit", return_value="c" * 40),
                    contextlib.redirect_stderr(printed),
                ):
                    self.assertEqual(bm25.main(["unused.jsonl"]), 1)
                load.assert_not_called()
                self.assertIn(bm25.INSTALL, printed.getvalue())


class TokensTest(unittest.TestCase):
    def test_order_of_the_steps(self) -> None:
        self.assertEqual(bm25.tokens("The Panels of Example Co, warmed in 2020!"), "panel exampl co warm 2020".split())
        self.assertEqual(bm25.tokens("Wills and ores"), ["will", "ore"])  # stop words go out before the stemmer

    def test_co2_rule(self) -> None:
        for text in ("CO2", "co2", "CO 2", "(CO2)", "co2-"):
            with self.subTest(text):
                self.assertEqual(bm25.tokens(text), ["carbon", "dioxid"])
        for text, expected in {"taco 2": ["taco", "2"], "co 2020": ["co", "2020"], "co2x": ["co2x"]}.items():
            with self.subTest(text):
                self.assertEqual(bm25.tokens(text), expected)

    def test_nothing_left(self) -> None:
        for text in ("", " ?! ", "It is not in the"):
            self.assertEqual(bm25.tokens(text), [])


class SearchTest(unittest.TestCase):
    """Three sentences with 4, 2 and 3 tokens (the title is one), so N = 3 and the average length is 3.

    "solar" is in 2 of them: idf = ln(1 + 1.5 / 2.5) = 0.4700036. "wind" is in 1: idf = ln(1 + 2.5 / 1.5) = 0.9808293.
    With k1 = 0.6 and b = 0.5 the length factor is 0.5 + 0.5 * 4 / 3 = 1.1666667 for the first
    and 0.8333333 for the second.
    """

    def setUp(self) -> None:
        self.index = index(_1="Solar solar wind.", _2="Solar.", _3="Coal, gas.")

    def assert_results(self, found: list, expected: list) -> None:
        self.assertEqual([s for s, _ in found], [s for s, _ in expected])
        for (_, actual), (_, wanted) in zip(found, expected, strict=True):
            self.assertAlmostEqual(actual, wanted, places=6)

    def test_one_word(self) -> None:
        # first: 0.4700036 * 2 * 1.6 / (2 + 0.6 * 1.1666667) = 0.5570413
        # second: 0.4700036 * 1.6 / (1 + 0.6 * 0.8333333) = 0.5013372
        self.assert_results(self.index.search("solar"), [("Acme:1", 0.5570413), ("Acme:2", 0.5013372)])

    def test_two_words_add_up(self) -> None:
        # wind in the first: 0.9808293 * 1.6 / (1 + 0.7) = 0.9231334
        self.assert_results(self.index.search("Wind or solar?"), [("Acme:1", 1.4801747), ("Acme:2", 0.5013372)])

    def test_repeated_query_word_counts_each_time(self) -> None:
        self.assert_results(self.index.search("solar solar"), [("Acme:1", 1.1140827), ("Acme:2", 1.0026744)])

    def test_the_title_is_searched(self) -> None:
        # in all 3: idf = ln(1 + 0.5 / 3.5) = 0.1335314; the shortest sentence is first
        self.assert_results(
            self.index.search("acme"), [("Acme:2", 0.1424335), ("Acme:3", 0.1335314), ("Acme:1", 0.1256766)]
        )

    def test_nothing_to_find(self) -> None:
        for query in ("", "?", "the", "unobtainium"):
            with self.subTest(query):
                self.assertEqual(self.index.search(query), [])
        self.assertEqual(bm25.Index([]).search("solar"), [])

    def test_ties_go_by_id_as_text_also_at_the_cut(self) -> None:
        tied = index(_9="Solar.", _2="Solar.", _10="Solar.", _1="Solar wind.")
        self.assertEqual([s for s, _ in tied.search("solar")], ["Acme:10", "Acme:2", "Acme:9", "Acme:1"])
        self.assertEqual([s for s, _ in tied.search("solar", 2)], ["Acme:10", "Acme:2"])

    def test_sentence_without_tokens(self) -> None:
        # It is never found, but N = 2 and the average length is 1: idf = ln(1 + 1.5 / 1.5) = ln 2, length factor 1.5
        found = bm25.Index([corpus.Sentence("a", "", "Is it?"), corpus.Sentence("b", "Acme", "Solar.")]).search("solar")
        self.assert_results(found, [("b", 0.6931472 * 1.6 / 1.9)])
        self.assertEqual(bm25.Index([corpus.Sentence("a", "", "Is it?")]).search("is it"), [])

    def test_depth(self) -> None:
        many = index(**{f"_{i}": "Solar." for i in range(60)})
        self.assertEqual(len(many.search("solar")), 50)


def synthetic_corpus() -> object:
    claims = {
        str(n): corpus.Claim(str(n), f"Secret claim {n}: solar.", {"Acme:1": "SUPPORTS"}) for n in range(1, 31)
    }
    sentences = {f"Acme:{i}": corpus.Sentence(f"Acme:{i}", "Acme", f"Secret solar {'wind ' * i}.") for i in range(1, 4)}
    return corpus.Corpus(claims, sentences)


class CommandTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "a.jsonl"
        self.corpus = synthetic_corpus()

    def command(self, *args: str, **commit: object) -> tuple[int, str]:
        text = io.StringIO()
        with (
            mock.patch.object(bm25.corpus_module, "load", return_value=self.corpus) as self.load,
            mock.patch.object(bm25, "current_commit", **(commit or {"return_value": "c" * 40})),
            contextlib.redirect_stdout(text),
            contextlib.redirect_stderr(text),
        ):
            return bm25.main([str(self.out), *args]), text.getvalue()

    def test_run_file_fits_the_scorer_and_holds_no_text_or_label(self) -> None:
        code, printed = self.command()
        self.assertEqual(code, 0, printed)
        run = score.read_run(self.out)
        self.assertEqual((run.row, run.set, run.depth, run.models, run.commit), ("A", "tuning", 50, {}, "c" * 40))
        self.assertEqual(set(run.results), {c.id for c in self.corpus.claims_in("tuning")})
        self.assertEqual(set(score.claim_scores(run, self.corpus)["recall@10"].values()), {1.0})
        content = self.out.read_text(encoding="utf-8") + printed
        for word in ("Secret", "secret", "solar", "SUPPORTS"):
            self.assertNotIn(word, content)

    def test_two_runs_are_the_same(self) -> None:
        first, second = (list(bm25.run_lines(self.corpus, "tuning", "2026-12-28", "c" * 40)) for _ in range(2))
        self.assertEqual(first, second)

    def test_final_set_is_refused_before_anything_is_read(self) -> None:
        with mock.patch.object(bm25.Index, "search") as search:
            code, printed = self.command("--set", "final")
            with self.assertRaises(bm25.RunRefused):
                next(bm25.run_lines(self.corpus, "final", "2026-12-28", "c" * 40))
        self.assertEqual(code, 1)
        self.assertIn("no search on the final set", printed)
        self.load.assert_not_called()
        search.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_only_tuning_claims_are_searched(self) -> None:
        with mock.patch.object(bm25.Index, "search", return_value=[]) as search:
            self.assertEqual(self.command()[0], 0)
        searched = [call.args[0] for call in search.call_args_list]
        self.assertEqual(searched, [c.text for c in self.corpus.claims_in("tuning")])

    def test_no_commit_no_file(self) -> None:
        code, printed = self.command(side_effect=bm25.RunRefused("commit first"))
        self.assertEqual((code, printed), (1, "error: commit first\n"))
        self.assertFalse(self.out.exists())


class CurrentCommitTest(unittest.TestCase):
    def test_only_a_committed_state_has_a_name(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {"GIT_CONFIG_GLOBAL": os.devnull}
        identity = ["-c", "user.name=Acme", "-c", "user.email=acme@example.com"]

        def git(*args: str) -> str:
            return subprocess.run(["git", "-C", tmp.name, *args], capture_output=True, text=True, check=True).stdout

        with mock.patch.dict(os.environ, env, clear=True):
            with self.assertRaisesRegex(bm25.RunRefused, "cannot name"):
                bm25.current_commit(root)  # not a repository
            git("init", "-q")
            (root / "data").mkdir()
            (root / "data/a.py").write_text("1", encoding="utf-8")
            with self.assertRaisesRegex(bm25.RunRefused, "commit the changes"):
                bm25.current_commit(root)
            git("add", ".")
            git(*identity, "commit", "-q", "-m", "x")
            (root / "notes.txt").write_text("not code of the run", encoding="utf-8")
            self.assertEqual(bm25.current_commit(root), git("rev-parse", "HEAD").strip())
            (root / "data/a.py").write_text("2", encoding="utf-8")
            with self.assertRaisesRegex(bm25.RunRefused, "commit the changes"):
                bm25.current_commit(root)


@unittest.skipUnless(climate_fever.CLIMATE_FEVER.path.exists(), "the dataset is not fetched (never in CI)")
class RealFileTest(unittest.TestCase):
    """The published numbers of the pilot, on the tuning set only."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = corpus.load()
        cls.index = bm25.Index(cls.corpus.sentences.values())
        cls.claims = cls.corpus.claims_in("tuning")
        cls.lists = {c.id: cls.index.search(c.text, 100) for c in cls.claims}
        cls.found = [c for c in cls.claims if c.relevant]

    def mean(self, metric: object, k: int) -> float:
        values = [metric(k, [s for s, _ in self.lists[c.id]], c.relevant) for c in self.found]
        return sum(values) / len(values)

    def test_row_a_through_the_scorer(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.jsonl"
            path.write_text(
                "\n".join(bm25.run_lines(self.corpus, "tuning", "2026-12-28", "c" * 40)), encoding="utf-8"
            )
            scores = score.claim_scores(score.read_run(path), self.corpus)
        self.assertAlmostEqual(sum(scores["recall@10"].values()) / 347, 0.452, delta=0.001)
        self.assertAlmostEqual(sum(scores["nDCG@10"].values()) / 347, 0.340, delta=0.001)
        self.assertEqual(list(scores["recall@10"].values()).count(0), 122)

    def test_recall_by_depth(self) -> None:
        published = re.search(r"^\| BM25 recall \| (.+) \|$", EVAL, re.M).group(1).split(" | ")
        self.assertEqual([f"{self.mean(metrics.recall_at, k):.3f}" for k in (5, 10, 20, 50, 100)], published)

    def test_refusal_numbers(self) -> None:
        def first(results: list) -> float:
            return results[0][1] if results else 0.0

        found = sorted(first(self.lists[c.id]) for c in self.found)
        none = [first(self.lists[c.id]) for c in self.claims if not c.relevant]
        questions = re.findall(r"^- (.+\?)$", EVAL.split("the BM25 pilot has seen them")[1], re.M)
        self.assertEqual(len(questions), 10)
        limit = found[len(found) // 10]
        self.assertEqual(f"{limit:.2f}", "14.13")
        self.assertEqual(sum(first(self.index.search(q)) < limit for q in questions), 9)
        self.assertEqual(f"{sum(s < limit for s in none) / len(none):.2f}", "0.13")
        self.assertEqual(f"{sum(s < limit for s in found) / len(found):.2f}", "0.10")
        wins = sum((a > b) + (a == b) / 2 for a in found for b in none)
        self.assertEqual(f"{wins / len(found) / len(none):.2f}", "0.53")


if __name__ == "__main__":
    unittest.main()
