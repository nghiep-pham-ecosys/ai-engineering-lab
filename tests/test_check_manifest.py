"""The data manifest: the real one, and one broken rule at a time on a synthetic repo."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import yaml

from checks.check_manifest import MANIFEST, ROOT, problems, tracked_files

COMMIT = "a" * 40
CONTENT = b"Acme,1\n"


class RepoManifestTest(unittest.TestCase):
    def test_repo_manifest(self) -> None:
        tracked = tracked_files(ROOT)
        self.assertIn("README.md", tracked)
        self.assertEqual(problems(ROOT, tracked), [])


class ProblemsTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tracked = [MANIFEST, "data/README.md", "data/fetch_acme.py"]
        self.fetched = {
            "name": "acme-fetched",
            "source": "https://example.com/acme",
            "commit": COMMIT,
            "url": f"https://example.com/acme/{COMMIT}/a.csv",
            "sha256": hashlib.sha256(CONTENT).hexdigest(),
            "size": len(CONTENT),
            "path": "data/downloads/a.csv",
            "licence_texts": "CC BY-SA 4.0",
            "licence_labels": "not stated",
            "committed": False,
            "read": yaml.safe_load("2026-12-28"),
        }
        self.committed = self.fetched | {
            "name": "acme-committed",
            "path": "data/b.csv",
            "sha256": hashlib.sha256(b"b").hexdigest(),
            "size": 1,
            "licence_labels": "CC0 1.0",
            "committed": True,
        }
        self.add("data/b.csv", b"b")

    def add(self, path: str, content: bytes) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        self.tracked.append(path)

    def found(self, *rows: object) -> list[str]:
        (self.root / MANIFEST).write_text(yaml.safe_dump({"datasets": list(rows)}), encoding="utf-8")
        return problems(self.root, self.tracked)

    def test_good_manifest(self) -> None:
        self.assertEqual(self.found(self.fetched, self.committed), [])

    def test_every_field_is_required(self) -> None:
        for field in self.fetched:
            with self.subTest(field=field):
                row = {key: value for key, value in self.fetched.items() if key != field}
                name = "row 1" if field == "name" else "acme-fetched"
                self.assertEqual(self.found(row, self.committed), [f"{MANIFEST}: {name}: {field} is missing"])

    def test_malformed_fields(self) -> None:
        cases = {
            "commit": "main",
            "sha256": "abc",
            "size": "7",
            "committed": "no",
            "read": "today",
            "source": "acme",
            "path": "a.csv",
            "url": "http://example.com",
            "licence_labels": "",
        }
        for field, value in cases.items():
            with self.subTest(field=field):
                expected = [f"{MANIFEST}: acme-fetched: {field} is not valid"]
                self.assertEqual(self.found(self.fetched | {field: value}, self.committed), expected)

    def test_url_must_hold_the_commit(self) -> None:
        row = self.fetched | {"url": "https://example.com/acme/main/a.csv"}
        self.assertEqual(
            self.found(row, self.committed), [f"{MANIFEST}: acme-fetched: url does not contain the commit"]
        )

    def test_unknown_field_and_bad_shapes(self) -> None:
        self.assertEqual(
            self.found(self.fetched | {"license": "x"}, self.committed),
            [f"{MANIFEST}: acme-fetched: unknown field license"],
        )
        self.assertEqual(self.found("acme", self.committed), [f"{MANIFEST}: row 1: the row is not a mapping"])
        (self.root / MANIFEST).write_text("", encoding="utf-8")
        self.assertEqual(problems(self.root, self.tracked), [f"{MANIFEST}: no list named datasets"])

    def test_name_and_path_are_used_once(self) -> None:
        self.assertEqual(
            self.found(self.fetched, self.fetched, self.committed),
            [f"{MANIFEST}: name acme-fetched is used twice", f"{MANIFEST}: path data/downloads/a.csv is used twice"],
        )

    def test_licence_of_a_committed_file(self) -> None:
        for licence, allowed in {
            "CC0": True,
            "CC BY 4.0": True,
            "CC BY-SA 3.0": True,
            "not stated": False,
            "CC BY-NC 4.0": False,
            "CC BY-NC-SA 4.0": False,
            "CC BY-ND 4.0": False,
            "MIT": False,
        }.items():
            for field in ("licence_texts", "licence_labels"):
                with self.subTest(licence=licence, field=field):
                    expected = [] if allowed else [f"data/b.csv: {field} {licence!r} does not allow a commit"]
                    self.assertEqual(self.found(self.committed | {field: licence}), expected)

    def test_committed_file_must_be_there_and_match(self) -> None:
        (self.root / "data/b.csv").write_bytes(b"c")
        self.assertEqual(
            self.found(self.committed), ["data/b.csv: the file does not match sha256 and size in the manifest"]
        )
        self.tracked.remove("data/b.csv")
        self.assertEqual(
            self.found(self.committed), ["data/b.csv: the manifest says committed, but the file is not in git"]
        )

    def test_data_file_without_a_row(self) -> None:
        self.assertEqual(self.found(self.fetched), [f"data/b.csv: no row in {MANIFEST}"])

    def test_fetched_file_in_git_under_any_name(self) -> None:
        self.add("data/downloads/a.csv", b"changed")
        self.add("projects/copy.txt", CONTENT)
        self.assertEqual(
            self.found(self.fetched, self.committed),
            [
                "data/downloads/a.csv: acme-fetched must stay out of git",
                "projects/copy.txt: acme-fetched must stay out of git",
            ],
        )


if __name__ == "__main__":
    unittest.main()
