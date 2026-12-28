"""Record and replay. Replay runs with every socket blocked; recording runs against a fake server on loopback."""

import contextlib
import dataclasses
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core import (
    CassetteClient,
    CassetteCorrupt,
    CassetteMiss,
    ChatClient,
    ChatRequest,
    TokenLimiter,
    TruncatedAnswer,
    Usage,
)
from core.cassette import load, request_hash
from fakeserver import FakeServer, completion
from netguard import SocketOpened, no_sockets

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "core/cassettes/example"
# The request of the committed recording, made on 2026-12-28 with a local Ollama.
RECORDED = ChatRequest(
    "qwen2.5-coder:0.5b",
    [{"role": "user", "content": "In one sentence: what is the band gap of a semiconductor?"}],
    max_tokens=120,
)
REQUEST = ChatRequest("example-model", [{"role": "user", "content": "Is it warm?"}])
KEY_NAME = "LAB_TEST_KEY"
KEY = "not-a-real-key"


def committed_cassettes() -> list[Path]:
    return sorted(path for top in ("core", "projects") for path in (ROOT / top).rglob("cassettes/**/*.json"))


class CommittedCassetteTest(unittest.TestCase):
    def test_local_model_recording_replays_offline_without_a_key(self) -> None:
        with mock.patch.dict(os.environ, clear=True), no_sockets():
            result = CassetteClient(EXAMPLE).chat(RECORDED)
        # What was recorded, not whether the model is right.
        self.assertTrue(result.text)
        self.assertEqual(result.usage, Usage(42, 22, 64))

    def test_the_guard_blocks_a_live_call(self) -> None:
        with no_sockets(), self.assertRaises(SocketOpened):
            ChatClient().chat(RECORDED)

    def test_every_committed_cassette_is_valid(self) -> None:
        paths = committed_cassettes()
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path.relative_to(ROOT)):
                load(path)
                data = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(list(data), ["request_sha256", "recorded", "request", "response"])
                self.assertEqual(list(data["recorded"]), ["date", "server", "model_digest"])

    def test_readme_examples_run_offline(self) -> None:
        blocks = re.findall(r"```python\n(.*?)```", (ROOT / "core/README.md").read_text(encoding="utf-8"), re.S)
        self.assertEqual(len(blocks), 2)
        names: dict = {}
        out = io.StringIO()
        with contextlib.chdir(ROOT), no_sockets(), contextlib.redirect_stdout(out):
            for block in blocks:
                exec(block, names)
        self.assertIn("64 tokens", out.getvalue())


class KeyTest(unittest.TestCase):
    def test_every_parameter_changes_the_key(self) -> None:
        user = {"role": "user", "content": "Is it warm?"}
        changes = {
            "model": "other-model",
            "messages": [{"role": "user", "content": "Is it warm? "}],
            "max_tokens": 511,
            "temperature": 0.1,
            "seed": 1,
        }
        self.assertEqual(set(changes), {field.name for field in dataclasses.fields(ChatRequest)})
        variants = [dataclasses.replace(REQUEST, **{name: value}) for name, value in changes.items()]
        variants += [
            dataclasses.replace(REQUEST, seed=None),
            dataclasses.replace(REQUEST, messages=[user | {"role": "system"}]),
            dataclasses.replace(REQUEST, messages=[user, user]),
        ]
        hashes = {request_hash(request.payload()) for request in [REQUEST, *variants]}
        self.assertEqual(len(hashes), len(variants) + 1)

    def test_same_request_written_differently_has_the_same_key(self) -> None:
        same = ChatRequest("example-model", ({"content": "Is it warm?", "role": "user"},), temperature=0)
        self.assertEqual(request_hash(same.payload()), request_hash(REQUEST.payload()))


class RecordTest(unittest.TestCase):
    def setUp(self) -> None:
        self.server = FakeServer()
        self.addCleanup(self.server.close)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name) / "suite"

    def record(self, request: ChatRequest = REQUEST, **settings: object) -> None:
        live = ChatClient(self.server.url, timeout=5, **settings)
        CassetteClient(self.folder, mode="record", live=live).chat(request)

    def test_record_then_replay(self) -> None:
        self.server.tags = {"models": [{"name": "example-model", "digest": "abc123"}]}
        self.record()
        [path] = self.folder.iterdir()
        recorded = json.loads(path.read_text(encoding="utf-8"))["recorded"]
        self.assertRegex(recorded.pop("date"), r"^\d{4}-\d{2}-\d{2}$")
        self.assertEqual(recorded, {"server": self.server.url, "model_digest": "abc123"})
        with no_sockets():
            result = CassetteClient(self.folder).chat(REQUEST)
        self.assertEqual((result.text, result.usage), ("Fine.", Usage(11, 4, 15)))

    def test_server_without_a_digest(self) -> None:
        self.record()
        [path] = self.folder.iterdir()
        self.assertIsNone(json.loads(path.read_text(encoding="utf-8"))["recorded"]["model_digest"])

    def test_record_calls_only_for_what_is_missing(self) -> None:
        self.record()
        self.record()
        self.assertEqual(len(self.server.chats()), 1)

    def test_key_never_reaches_a_cassette(self) -> None:
        with mock.patch.dict(os.environ, {KEY_NAME: KEY}):
            self.record(api_key_env=KEY_NAME)
        self.assertEqual(self.server.chats()[0][1]["Authorization"], f"Bearer {KEY}")
        [path] = self.folder.iterdir()
        text = path.read_text(encoding="utf-8")
        for secret in (KEY, KEY_NAME, "authorization", "bearer"):
            self.assertNotIn(secret.lower(), text.lower())

    def test_truncated_answer_raises_in_both_modes(self) -> None:
        self.server.body = json.dumps(completion("It is", "length")).encode()
        with self.assertRaises(TruncatedAnswer):
            self.record()
        with no_sockets(), self.assertRaises(TruncatedAnswer) as caught:
            CassetteClient(self.folder).chat(REQUEST)
        self.assertEqual(caught.exception.result.text, "It is")

    def test_replayed_calls_take_no_budget(self) -> None:
        limiter = TokenLimiter(10_000, 10, clock=lambda: 0.0)
        for _ in range(3):  # the first call is live, the other two are replayed
            self.record(limiter=limiter)
        self.assertEqual(limiter.used(), 15)

    def test_miss_names_the_request_and_how_to_record(self) -> None:
        question = "one two three four five six seven eight nine"
        request = dataclasses.replace(REQUEST, messages=[{"role": "user", "content": question}])
        with no_sockets(), self.assertRaises(CassetteMiss) as caught:
            CassetteClient(self.folder).chat(request)
        message = str(caught.exception)
        for part in ("example-model", request_hash(request.payload())[:8], "seven eight'", "mode='record'"):
            self.assertIn(part, message)
        self.assertNotIn("nine", message)

    def test_changed_parameter_is_a_miss(self) -> None:
        self.record()
        with no_sockets(), self.assertRaises(CassetteMiss):
            CassetteClient(self.folder).chat(dataclasses.replace(REQUEST, temperature=0.5))

    def test_corrupt_cassettes(self) -> None:
        self.record()
        [path] = self.folder.iterdir()
        good = path.read_text(encoding="utf-8")
        cases = {
            "half a file": good[: len(good) // 2],
            "empty": "",
            "a list": "[]",
            "no usage": good.replace('"usage"', '"use"'),
            "text as usage": good.replace('"total_tokens": 15', '"total_tokens": "15"'),
            "edited request": good.replace("Is it warm?", "Is it cold?"),
        }
        for name, text in cases.items():
            with self.subTest(name), no_sockets(), self.assertRaisesRegex(CassetteCorrupt, path.name):
                self.assertNotEqual(text, good)
                path.write_text(text, encoding="utf-8")
                CassetteClient(self.folder).chat(REQUEST)

    def test_load_finds_an_edit_without_knowing_the_request(self) -> None:
        self.record()
        [path] = self.folder.iterdir()
        good = path.read_text(encoding="utf-8")
        stored_hash = request_hash(REQUEST.payload())
        for old, new in (("Is it warm?", "Is it cold?"), (stored_hash, "0" * 64)):
            with self.subTest(new), self.assertRaisesRegex(CassetteCorrupt, "does not match its hash"):
                path.write_text(good.replace(old, new), encoding="utf-8")
                load(path)
        path.write_text(good, encoding="utf-8")
        with self.assertRaisesRegex(CassetteCorrupt, "does not match its hash"):
            load(path.rename(path.with_name("renamed.json")))

    def test_record_needs_an_explicit_switch(self) -> None:
        live = ChatClient(self.server.url)
        for settings in ({"live": live}, {"mode": "record"}, {"mode": "auto", "live": live}):
            with self.subTest(settings), self.assertRaises(ValueError):
                CassetteClient(self.folder, **settings)


if __name__ == "__main__":
    unittest.main()
