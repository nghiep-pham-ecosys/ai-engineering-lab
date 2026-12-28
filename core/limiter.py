"""A tokens-per-minute and requests-per-minute budget for one process. The rules are in core/README.md."""

import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.client import ChatRequest

WINDOW_S = 60.0
# A waiting caller looks again at least this often, because a correction can free tokens early.
POLL_S = 1.0
BYTES_PER_TOKEN = 3
# Tokenizers split numbers and formulas almost byte by byte.
DENSE_RE = re.compile(r"\s?\d|[^\w\s]")
TOKENS_PER_MESSAGE = 8
TOKENS_PER_REQUEST = 24


class RequestTooLarge(ValueError):
    """The request can never fit the budget, so waiting would not help."""


@dataclass
class Reservation:
    """Tokens taken from the window at time `at`."""

    at: float
    tokens: int


def estimate_tokens(request: "ChatRequest") -> int:
    """Prompt tokens by a rule of thumb, plus the chat template, plus the whole of `max_tokens`.

    Digits and symbols count one token per byte, all other text one token per 3 bytes.
    """
    prompt = 0
    for message in request.messages:
        size = len(message["content"].encode("utf-8"))
        dense = len("".join(DENSE_RE.findall(message["content"])).encode("utf-8"))
        prompt += dense - (-(size - dense) // BYTES_PER_TOKEN) + TOKENS_PER_MESSAGE
    return prompt + TOKENS_PER_REQUEST + request.max_tokens


class TokenLimiter:
    """Sliding window: the calls that started in the last 60 s never add up to more than the budget."""

    def __init__(
        self,
        tokens_per_minute: int,
        requests_per_minute: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if tokens_per_minute < 1 or requests_per_minute < 1:
            raise ValueError("both budgets must be at least 1")
        self.tokens_per_minute = tokens_per_minute
        self.requests_per_minute = requests_per_minute
        self._clock = clock
        self._sleep = sleep
        self._window: deque[Reservation] = deque()
        self._lock = threading.Lock()  # guards _window; never held while sleeping
        self._turn = threading.Lock()  # one waiter at a time, so small requests cannot starve a large one

    def acquire(self, tokens: int) -> Reservation:
        """Wait until `tokens` fit into the window, then take them."""
        if tokens > self.tokens_per_minute:
            raise RequestTooLarge(
                f"the request needs about {tokens} tokens (prompt plus max_tokens) and the whole budget is "
                f"{self.tokens_per_minute} per minute; shorten the prompt or lower max_tokens"
            )
        with self._turn:
            while True:
                with self._lock:
                    now = self._clock()
                    self._drop_expired(now)
                    if self._fits(tokens):
                        reservation = Reservation(now, tokens)
                        self._window.append(reservation)
                        return reservation
                    wait = self._window[0].at + WINDOW_S - now
                self._sleep(min(wait, POLL_S))

    def settle(self, reservation: Reservation, tokens: int) -> None:
        """Replace the estimate with the real usage. The start time stays."""
        with self._lock:
            reservation.tokens = tokens

    def used(self) -> int:
        """Tokens in the window now."""
        with self._lock:
            self._drop_expired(self._clock())
            return sum(entry.tokens for entry in self._window)

    def _fits(self, tokens: int) -> bool:
        used = sum(entry.tokens for entry in self._window)
        return used + tokens <= self.tokens_per_minute and len(self._window) < self.requests_per_minute

    def _drop_expired(self, now: float) -> None:
        while self._window and now >= self._window[0].at + WINDOW_S:
            self._window.popleft()
