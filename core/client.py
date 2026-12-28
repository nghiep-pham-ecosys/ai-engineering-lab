"""Chat completions against any OpenAI-compatible server. Stdlib only; every `ChatClient.chat` is a live call."""

import http.client
import json
import os
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

from core.limiter import TokenLimiter, estimate_tokens

OLLAMA_URL = "http://localhost:11434/v1"
ERROR_BODY_CHARS = 300


class ChatError(Exception):
    """Base of every error that a chat call raises on purpose."""


class ServerUnreachable(ChatError):
    """No answer: connection refused, name not found, connection lost or timeout."""


class HTTPStatusError(ChatError):
    """The server answered with a status other than 2xx. Redirects are not followed, so they land here too."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


class BadResponse(ChatError):
    """The body is cut short, is not JSON, or lacks a field that a chat completion must have."""


class TruncatedAnswer(ChatError):
    """The model stopped at `max_tokens`. The partial answer and its usage are in `result`."""

    def __init__(self, result: "ChatResult") -> None:
        super().__init__(
            f"{result.model} stopped at max_tokens after {result.usage.completion_tokens} tokens; "
            "raise max_tokens or read the partial answer from .result"
        )
        self.result = result


@dataclass(frozen=True)
class ChatRequest:
    """Everything that changes the answer, and nothing else. `seed=None` leaves the seed to the server."""

    model: str
    messages: Sequence[Mapping[str, str]]
    max_tokens: int = 512
    temperature: float = 0.0
    seed: int | None = 0

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("model is empty")
        if not self.messages:
            raise ValueError("messages is empty")
        for message in self.messages:
            if set(message) != {"role", "content"} or not all(isinstance(v, str) for v in message.values()):
                raise ValueError("each message needs exactly a role and a content, both text")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        # Copy the messages, and make 0 and 0.0 the same request.
        object.__setattr__(self, "messages", tuple(dict(message) for message in self.messages))
        object.__setattr__(self, "temperature", float(self.temperature))

    def payload(self) -> dict:
        """The JSON body to send. The cassette key is the hash of this body."""
        body = {
            "model": self.model,
            "messages": [{"role": m["role"], "content": m["content"]} for m in self.messages],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if self.seed is not None:
            body["seed"] = self.seed
        return body


@dataclass(frozen=True)
class Usage:
    """Token counts as the server reported them."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} is not a token count")


@dataclass(frozen=True)
class ChatResult:
    """One answer. `model` is the name the server reported, which can differ from the requested one."""

    text: str
    finish_reason: str
    model: str
    usage: Usage

    def __post_init__(self) -> None:
        for name in ("text", "finish_reason", "model"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"{name} is not text")

    def complete(self) -> "ChatResult":
        """This result, or `TruncatedAnswer` when the model ran into `max_tokens`."""
        if self.finish_reason == "length":
            raise TruncatedAnswer(self)
        return self


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib would send the Authorization header on to the new host."""

    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


class ChatClient:
    """A live client. `api_key_env` is the NAME of an environment variable; its value is read at each call."""

    def __init__(
        self,
        base_url: str = OLLAMA_URL,
        *,
        timeout: float = 120.0,
        api_key_env: str | None = None,
        limiter: TokenLimiter | None = None,
    ) -> None:
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("base_url must look like http://host:port/v1")
        if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
            # The base URL is stored in cassettes and shown in errors.
            raise ValueError("base_url must not hold credentials, a query or a fragment")
        if timeout is None or timeout <= 0:
            raise ValueError("timeout must be a positive number of seconds")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.api_key_env = api_key_env
        self.limiter = limiter
        self._opener = urllib.request.build_opener(_NoRedirect)
        self._digests: dict[str, str | None] = {}

    def chat(self, request: ChatRequest) -> ChatResult:
        """The complete answer, or a `ChatError`."""
        return self.fetch(request).complete()

    def fetch(self, request: ChatRequest) -> ChatResult:
        """Like `chat`, but an answer cut at `max_tokens` is returned, not raised."""
        headers = {"Content-Type": "application/json"}
        secret = self._api_key()
        if secret:
            headers["Authorization"] = f"Bearer {secret}"
        body = json.dumps(request.payload(), allow_nan=False).encode()
        reservation = self.limiter.acquire(estimate_tokens(request)) if self.limiter else None
        result = self._parse(self._send(f"{self.base_url}/chat/completions", body, headers, secret))
        if reservation is not None:
            # A failed call never gets here and keeps its estimate: the server may have counted it.
            self.limiter.settle(reservation, result.usage.total_tokens)
        return result

    def model_digest(self, model: str) -> str | None:
        """The digest of the model file from Ollama's own API; None when the server has no such API."""
        if model not in self._digests:
            self._digests[model] = self._find_digest(model)
        return self._digests[model]

    def _find_digest(self, model: str) -> str | None:
        try:
            tags = json.loads(self._send(f"{self.base_url.removesuffix('/v1')}/api/tags", None, {}, ""))
            return next((str(m["digest"]) for m in tags["models"] if m["name"] == model), None)
        except (ChatError, ValueError, KeyError, TypeError):
            return None

    def _api_key(self) -> str:
        if self.api_key_env is None:
            return ""
        secret = os.environ.get(self.api_key_env, "").strip()
        if not secret:
            raise ChatError(f"environment variable {self.api_key_env} is not set")
        return secret

    def _send(self, url: str, body: bytes | None, headers: dict[str, str], secret: str) -> bytes:
        try:
            http_request = urllib.request.Request(url, data=body, headers=headers)
            with self._opener.open(http_request, timeout=self.timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            raise HTTPStatusError(f"{url} answered HTTP {error.code}: {_excerpt(error, secret)}", error.code) from None
        except http.client.IncompleteRead as error:
            raise BadResponse(f"{url} closed the connection after {len(error.partial)} bytes of the body") from None
        except TimeoutError:
            raise ServerUnreachable(f"{url} gave no answer within {self.timeout} s") from None
        except OSError as error:
            reason = getattr(error, "reason", None) or error
            if isinstance(reason, TimeoutError):
                raise ServerUnreachable(f"{url} gave no answer within {self.timeout} s") from None
            raise ServerUnreachable(f"cannot reach {url}: {reason}") from None
        except http.client.HTTPException as error:
            raise BadResponse(f"{url} did not answer with valid HTTP: {type(error).__name__}") from None

    def _parse(self, body: bytes) -> ChatResult:
        try:
            data = json.loads(body)
        except ValueError:
            raise BadResponse(f"{self.base_url} sent a body that is not JSON ({len(body)} bytes)") from None
        try:
            choice, usage = data["choices"][0], data["usage"]
            return ChatResult(
                text=choice["message"]["content"],
                finish_reason=choice["finish_reason"],
                model=data["model"],
                usage=Usage(usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]),
            )
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise BadResponse(
                f"{self.base_url} sent JSON that is not a chat completion: {type(error).__name__}: {error}"
            ) from None


def _excerpt(error: urllib.error.HTTPError, secret: str) -> str:
    """The start of an error body. Some servers repeat the key they reject, so it is masked first."""
    try:
        text = error.read().decode("utf-8", "replace")
    except (OSError, http.client.HTTPException):
        return "(no readable body)"
    if secret:
        text = text.replace(secret, "[key]")
    return " ".join(text.split())[:ERROR_BODY_CHARS] or "(empty body)"
