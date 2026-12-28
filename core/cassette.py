"""Record chat answers to JSON files and replay them. The format is decided in docs/adr/0001-cassette-format.md."""

import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from core.client import ChatClient, ChatError, ChatRequest, ChatResult, Usage

NAME_CHARS = 16


class CassetteMiss(ChatError):
    """No recording for this request."""


class CassetteCorrupt(ChatError):
    """The file is not a cassette, or its request does not match its name."""


def request_hash(payload: dict) -> str:
    """SHA-256 of the request body as JSON with sorted keys."""
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load(path: Path) -> tuple[dict, ChatResult]:
    """The request body and the answer in one cassette file, checked."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        request, response, stored_hash = data["request"], data["response"], data["request_sha256"]
        result = ChatResult(
            text=response["text"],
            finish_reason=response["finish_reason"],
            model=response["model"],
            usage=Usage(**response["usage"]),
        )
        actual_hash = request_hash(request)
    except (ValueError, KeyError, TypeError) as error:
        raise CassetteCorrupt(f"{path} is not a cassette ({type(error).__name__}: {error})") from None
    if actual_hash != stored_hash or path.stem != actual_hash[:NAME_CHARS]:
        raise CassetteCorrupt(f"{path}: the request in the file does not match its hash; delete it and record again")
    return request, result


class CassetteClient:
    """Same `chat` as `ChatClient`, answered from `directory`.

    Replay is the default and has no live client, so it cannot open a socket. Mode "record" needs `live`; it calls
    the model only for requests that have no file yet.
    """

    def __init__(
        self, directory: str | Path, *, mode: Literal["replay", "record"] = "replay", live: ChatClient | None = None
    ) -> None:
        if mode not in ("replay", "record"):
            raise ValueError("mode must be 'replay' or 'record'")
        if (mode == "record") != (live is not None):
            raise ValueError("mode 'record' needs a live client, and only mode 'record' takes one")
        self.directory = Path(directory)
        self._live = live

    def chat(self, request: ChatRequest) -> ChatResult:
        """The complete answer, or a `ChatError`. An answer cut at `max_tokens` raises in both modes."""
        payload = request.payload()
        path = self.directory / f"{request_hash(payload)[:NAME_CHARS]}.json"
        if path.exists():
            stored_request, result = load(path)
            if stored_request != payload:
                raise CassetteCorrupt(f"{path} holds another request")
        elif self._live is None:
            raise CassetteMiss(self._miss_message(request, path))
        else:
            result = self._live.fetch(request)
            self._write(path, payload, result, self._live)
        return result.complete()

    def _miss_message(self, request: ChatRequest, path: Path) -> str:
        words = " ".join(request.messages[-1]["content"].split()[:8])[:80]
        return (
            f"no cassette for model {request.model!r}, request {path.stem[:8]}, last message {words!r} "
            f"in {self.directory}. To record it, run the same code once with "
            f"CassetteClient(directory, mode='record', live=ChatClient(base_url)); see core/README.md"
        )

    @staticmethod
    def _write(path: Path, payload: dict, result: ChatResult, live: ChatClient) -> None:
        data = {
            "request_sha256": request_hash(payload),
            "recorded": {
                "date": datetime.now(UTC).date().isoformat(),
                "server": live.base_url,
                "model_digest": live.model_digest(payload["model"]),
            },
            "request": payload,
            "response": asdict(result),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write beside the target, then rename: a stopped run leaves no half cassette.
        handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                file.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
            os.chmod(temporary, 0o644)
            os.replace(temporary, path)
        except BaseException:
            os.unlink(temporary)
            raise
