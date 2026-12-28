"""A chat server on a free loopback port. It answers with what the test sets and keeps what it received."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def completion(text: str = "Fine.", finish_reason: str = "stop", prompt: int = 11, answer: int = 4) -> dict:
    return {
        "model": "example-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": answer, "total_tokens": prompt + answer},
    }


class FakeServer:
    """`status`, `body` and `headers` shape the chat answer; `tags` the answer of Ollama's /api/tags (None: 404)."""

    def __init__(self) -> None:
        self.status = 200
        self.body = json.dumps(completion()).encode()
        self.headers: dict[str, str] = {}
        self.tags: dict | None = None
        self.hold: threading.Event | None = None  # when set, the server waits for it before it answers
        self.requests: list[tuple[str, dict[str, str], bytes]] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.keep()
                if fake.hold:
                    fake.hold.wait(10)
                self.answer(fake.status, fake.body, fake.headers)

            def do_GET(self) -> None:
                self.keep()
                self.answer(404 if fake.tags is None else 200, json.dumps(fake.tags).encode(), {})

            def keep(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                fake.requests.append((self.path, dict(self.headers), body))

            def answer(self, status: int, body: bytes, headers: dict[str, str]) -> None:
                try:
                    self.send_response(status)
                    for name, value in ({"Content-Length": str(len(body))} | headers).items():
                        self.send_header(name, value)
                    self.end_headers()
                    self.wfile.write(body)
                except OSError:
                    pass  # the client gave up, as the timeout test wants

            def log_message(self, *args: object) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self._thread.start()

    def chats(self) -> list[tuple[str, dict[str, str], bytes]]:
        return [request for request in self.requests if request[0] == "/v1/chat/completions"]

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
