"""The layout of the lab (ecosys ADR 0004): every folder explains itself and every project has the template's files."""

import json
import re
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("core", "checks", "data", "infra", "docs/adr", "projects")
TEMPLATE_FILES = ("README.md", "spec.md", "eval/README.md", "card.md", "runbook.md", "lesson.md", "quiz.json")
PROJECT_RE = re.compile(r"[0-9]{2}-[a-z0-9]+(-[a-z0-9]+)*")
FRONT_MATTER_KEYS = ["number", "name", "status", "gate", "autonomy", "started", "finished"]


def problems(root: Path) -> list[str]:
    """What is missing or misnamed under `root`, one line each."""
    out = [f"{folder}/README.md is missing" for folder in FOLDERS if not (root / folder / "README.md").is_file()]
    projects = root / "projects"
    names = sorted(p.name for p in projects.iterdir() if p.is_dir()) if projects.is_dir() else []
    if "_template" not in names:
        out.append("projects/_template is missing")
    for name in names:
        if name != "_template" and not PROJECT_RE.fullmatch(name):
            out.append(f"projects/{name}: the name must look like 02-hybrid-search")
        out += [f"projects/{name}/{file} is missing" for file in TEMPLATE_FILES if not (projects / name / file).is_file()]
    return out


def front_matter_keys(text: str) -> list[str]:
    """The keys between the two `---` lines at the top of a README."""
    match = re.match(r"---\n(.*?)\n---\n", text, re.S)
    return [line.split(":", 1)[0] for line in match.group(1).splitlines()] if match else []


class LayoutTest(unittest.TestCase):
    def test_repo_layout(self) -> None:
        self.assertEqual(problems(ROOT), [])

    def test_template_front_matter(self) -> None:
        text = (ROOT / "projects/_template/README.md").read_text(encoding="utf-8")
        self.assertEqual(front_matter_keys(text), FRONT_MATTER_KEYS)

    def test_template_quiz_is_empty_and_valid(self) -> None:
        quiz = json.loads((ROOT / "projects/_template/quiz.json").read_text(encoding="utf-8"))
        self.assertEqual(quiz, {"pass_mark": 0.8, "items": []})


class ProblemsTest(unittest.TestCase):
    """`problems` on a synthetic tree, so a check that finds nothing cannot pass by accident."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for folder in FOLDERS:
            self.write(f"{folder}/README.md")
        self.add_project("_template")

    def write(self, path: str) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x", encoding="utf-8")

    def add_project(self, name: str) -> None:
        for file in TEMPLATE_FILES:
            self.write(f"projects/{name}/{file}")

    def test_complete_tree(self) -> None:
        self.add_project("02-example-search")
        self.assertEqual(problems(self.root), [])

    def test_missing_folder_readme(self) -> None:
        (self.root / "core/README.md").unlink()
        self.assertEqual(problems(self.root), ["core/README.md is missing"])

    def test_missing_template_file(self) -> None:
        (self.root / "projects/_template/card.md").unlink()
        self.assertEqual(problems(self.root), ["projects/_template/card.md is missing"])

    def test_project_without_a_template_file(self) -> None:
        self.add_project("02-example-search")
        (self.root / "projects/02-example-search/runbook.md").unlink()
        self.assertEqual(problems(self.root), ["projects/02-example-search/runbook.md is missing"])

    def test_badly_named_project(self) -> None:
        self.add_project("Search")
        self.assertEqual(problems(self.root), ["projects/Search: the name must look like 02-hybrid-search"])


if __name__ == "__main__":
    unittest.main()
