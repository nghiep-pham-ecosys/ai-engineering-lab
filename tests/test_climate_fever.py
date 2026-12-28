"""The fetch script, against a fake server on loopback and with synthetic content."""

import contextlib
import dataclasses
import hashlib
import http.client
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

from data import climate_fever
from data.climate_fever import CLIMATE_FEVER, DatasetError, PinnedFile, fetch, read
from fakeserver import FakeServer
from netguard import no_sockets

ROOT = Path(__file__).resolve().parents[1]


class FetchTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.server = FakeServer()
        self.addCleanup(self.server.close)
        self.server.tags = {"claim": "Example Co says that ice is warm."}  # any GET answers with this
        self.content = json.dumps(self.server.tags).encode()
        self.file = PinnedFile(
            url=f"{self.server.url}/file.jsonl",
            sha256=hashlib.sha256(self.content).hexdigest(),
            size=len(self.content),
            path=Path(tmp.name) / "downloads/file.jsonl",
        )

    def assert_nothing_saved(self) -> None:
        folder = self.file.path.parent
        self.assertEqual(list(folder.iterdir()) if folder.exists() else [], [])

    def test_good_file_is_saved_and_not_downloaded_again(self) -> None:
        self.assertTrue(fetch(self.file))
        self.assertEqual([p.name for p in self.file.path.parent.iterdir()], ["file.jsonl"])
        self.assertEqual(read(self.file), self.content)
        with no_sockets():
            self.assertFalse(fetch(self.file))
        self.assertEqual(len(self.server.requests), 1)

    def test_other_content_of_the_same_size_stops(self) -> None:
        self.server.tags = {"claim": "Example Co says that ice is cold."}
        with self.assertRaisesRegex(
            DatasetError, f"not the pinned file: expected .* SHA-256 {self.file.sha256}, got"
        ) as caught:
            fetch(self.file)
        self.assertNotIn("ice", str(caught.exception))
        self.assert_nothing_saved()

    def test_larger_file_stops_without_reading_all_of_it(self) -> None:
        self.server.tags = {"claim": "x" * 100_000}
        received = []
        original = http.client.HTTPResponse.read

        def counting_read(response: http.client.HTTPResponse, amount: int | None = None) -> bytes:
            received.append(original(response, amount))
            return received[-1]

        with (
            mock.patch.object(http.client.HTTPResponse, "read", counting_read),
            self.assertRaisesRegex(DatasetError, f"larger than {self.file.size} bytes"),
        ):
            fetch(self.file)
        self.assertEqual(len(b"".join(received)), self.file.size + 1)
        self.assert_nothing_saved()

    def test_shorter_file_stops(self) -> None:
        self.server.tags = {}
        with self.assertRaisesRegex(DatasetError, "got 2 bytes"):
            fetch(self.file)
        self.assert_nothing_saved()

    def test_http_error_stops(self) -> None:
        self.server.tags = None
        with self.assertRaisesRegex(DatasetError, "cannot download .*404"):
            fetch(self.file)
        self.assert_nothing_saved()

    def test_failed_save_leaves_no_file(self) -> None:
        with mock.patch.object(climate_fever.os, "replace", side_effect=OSError("disk")), self.assertRaises(OSError):
            fetch(self.file)
        self.assert_nothing_saved()

    def test_different_local_file_is_reported_and_left_alone(self) -> None:
        self.file.path.parent.mkdir()
        self.file.path.write_bytes(b"other")
        with no_sockets(), self.assertRaisesRegex(DatasetError, "Delete it and run the command again"):
            fetch(self.file)
        self.assertEqual(self.file.path.read_bytes(), b"other")
        with self.assertRaisesRegex(DatasetError, "not the pinned file"):
            read(self.file)

    def test_missing_file_names_the_command(self) -> None:
        with self.assertRaisesRegex(DatasetError, "python3 -m data.climate_fever"):
            read(self.file)

    def test_command_exit_codes(self) -> None:
        bad = dataclasses.replace(self.file, sha256="0" * 64)
        for file, code in ((bad, 1), (self.file, 0)):
            out = io.StringIO()
            with (
                self.subTest(code=code),
                mock.patch.object(climate_fever.fetch, "__defaults__", (file,)),
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(out),
            ):
                self.assertEqual(climate_fever.main(), code)
                self.assertNotIn("Example Co", out.getvalue())


class PinTest(unittest.TestCase):
    def test_script_and_manifest_agree(self) -> None:
        rows = yaml.safe_load((ROOT / "data/manifest.yaml").read_text(encoding="utf-8"))["datasets"]
        row = next(row for row in rows if row["name"] == "climate-fever")
        self.assertEqual(
            (row["url"], row["sha256"], row["size"], ROOT / row["path"], row["committed"]),
            (CLIMATE_FEVER.url, CLIMATE_FEVER.sha256, CLIMATE_FEVER.size, CLIMATE_FEVER.path, False),
        )

    def test_target_folder_is_ignored_by_git(self) -> None:
        folder = f"{CLIMATE_FEVER.path.parent.relative_to(ROOT)}/"
        self.assertIn(folder, (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines())


if __name__ == "__main__":
    unittest.main()
