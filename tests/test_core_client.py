"""The live client against a fake server on loopback. No model and no provider is called."""

import json
import os
import socket
import threading
import time
import unittest
from unittest import mock

from core import (
    BadResponse,
    ChatClient,
    ChatError,
    ChatRequest,
    HTTPStatusError,
    ServerUnreachable,
    TokenLimiter,
    TruncatedAnswer,
    Usage,
    estimate_tokens,
)
from fakeserver import FakeServer, completion

REQUEST = ChatRequest("example-model", [{"role": "user", "content": "Is it warm?"}], max_tokens=50, seed=7)
KEY_NAME = "LAB_TEST_KEY"
KEY = "not-a-real-key"


class ClientTest(unittest.TestCase):
    def setUp(self) -> None:
        self.server = FakeServer()
        self.addCleanup(self.server.close)
        self.client = ChatClient(self.server.url, timeout=5)

    def test_answer_and_request_body(self) -> None:
        result = self.client.chat(REQUEST)
        self.assertEqual((result.text, result.finish_reason), ("Fine.", "stop"))
        self.assertEqual(result.usage, Usage(11, 4, 15))
        [(_, headers, body)] = self.server.chats()
        self.assertEqual(
            json.loads(body),
            {
                "model": "example-model",
                "messages": [{"role": "user", "content": "Is it warm?"}],
                "max_tokens": 50,
                "temperature": 0.0,
                "seed": 7,
            },
        )
        self.assertNotIn("Authorization", headers)

    def test_key_is_sent_and_never_shown(self) -> None:
        client = ChatClient(self.server.url, timeout=5, api_key_env=KEY_NAME)
        self.server.status, self.server.body = 401, f"wrong key {KEY}".encode()
        with mock.patch.dict(os.environ, {KEY_NAME: KEY}), self.assertRaises(HTTPStatusError) as caught:
            client.chat(REQUEST)
        self.assertEqual(self.server.chats()[0][1]["Authorization"], f"Bearer {KEY}")
        self.assertIn("wrong key [key]", str(caught.exception))
        self.assertNotIn(KEY, repr(vars(client)))

    def test_missing_key_names_the_variable(self) -> None:
        client = ChatClient(self.server.url, timeout=5, api_key_env=KEY_NAME)
        with mock.patch.dict(os.environ), self.assertRaisesRegex(ChatError, KEY_NAME):
            os.environ.pop(KEY_NAME, None)
            client.chat(REQUEST)
        self.assertEqual(self.server.requests, [])

    def test_http_error_has_status_and_body(self) -> None:
        self.server.status, self.server.body = 429, b"slow down"
        with self.assertRaisesRegex(HTTPStatusError, "HTTP 429: slow down") as caught:
            self.client.chat(REQUEST)
        self.assertEqual(caught.exception.status, 429)

    def test_redirect_is_an_error(self) -> None:
        self.server.status, self.server.headers = 302, {"Location": "/elsewhere"}
        with self.assertRaisesRegex(HTTPStatusError, "HTTP 302"):
            self.client.chat(REQUEST)
        self.assertEqual(len(self.server.requests), 1)

    def test_bad_bodies(self) -> None:
        no_usage = completion()
        del no_usage["usage"]
        no_text = completion()
        no_text["choices"][0]["message"]["content"] = None
        cases = {
            "not json": b"<html>",
            "not a completion": b"[]",
            "no choices": json.dumps(completion() | {"choices": []}).encode(),
            "no usage": json.dumps(no_usage).encode(),
            "no text": json.dumps(no_text).encode(),
        }
        for name, body in cases.items():
            with self.subTest(name), self.assertRaises(BadResponse):
                self.server.body = body
                self.client.chat(REQUEST)

    def test_body_cut_short(self) -> None:
        self.server.headers = {"Content-Length": "100000"}
        with self.assertRaisesRegex(BadResponse, "closed the connection"):
            self.client.chat(REQUEST)

    def test_truncated_answer_keeps_the_partial_result(self) -> None:
        self.server.body = json.dumps(completion("It is", "length")).encode()
        with self.assertRaisesRegex(TruncatedAnswer, "max_tokens") as caught:
            self.client.chat(REQUEST)
        self.assertEqual(caught.exception.result.text, "It is")
        self.assertEqual(self.client.fetch(REQUEST).finish_reason, "length")

    def test_timeout(self) -> None:
        self.server.hold = threading.Event()
        self.addCleanup(self.server.hold.set)
        start = time.monotonic()
        with self.assertRaisesRegex(ServerUnreachable, "within 0.1 s"):
            ChatClient(self.server.url, timeout=0.1).chat(REQUEST)
        self.assertLess(time.monotonic() - start, 2)

    def test_nothing_listens(self) -> None:
        with socket.socket() as probe:  # bound but not listening: the port is ours and refuses connections
            probe.bind(("127.0.0.1", 0))
            with self.assertRaisesRegex(ServerUnreachable, "cannot reach"):
                ChatClient(f"http://127.0.0.1:{probe.getsockname()[1]}/v1", timeout=5).chat(REQUEST)

    def test_bad_settings(self) -> None:
        for url in ("localhost:11434", "ftp://example.org", "http://user:pw@example.org/v1", "http://example.org/v1?k=1"):
            with self.subTest(url), self.assertRaises(ValueError):
                ChatClient(url)
        for timeout in (None, 0, -1):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                ChatClient(timeout=timeout)

    def test_limiter_gets_the_estimate_then_the_real_usage(self) -> None:
        limiter = TokenLimiter(1000, 10, clock=lambda: 0.0)
        client = ChatClient(self.server.url, timeout=5, limiter=limiter)
        client.chat(REQUEST)
        self.assertEqual(limiter.used(), 15)
        self.server.status = 500
        with self.assertRaises(HTTPStatusError):
            client.chat(REQUEST)
        self.assertEqual(limiter.used(), 15 + estimate_tokens(REQUEST))


class RequestTest(unittest.TestCase):
    def test_bad_requests(self) -> None:
        good = {"model": "m", "messages": [{"role": "user", "content": "x"}]}
        for change in (
            {"model": ""},
            {"messages": []},
            {"messages": [{"role": "user"}]},
            {"messages": [{"role": "user", "content": "x", "name": "y"}]},
            {"messages": [{"role": "user", "content": None}]},
            {"max_tokens": 0},
        ):
            with self.subTest(change), self.assertRaises(ValueError):
                ChatRequest(**(good | change))


if __name__ == "__main__":
    unittest.main()
