"""The token budget with a fake clock and a fake sleep: no test waits for the budget."""

import threading
import time
import unittest

from core import ChatRequest, RequestTooLarge, TokenLimiter, estimate_tokens


class FakeTime:
    def __init__(self) -> None:
        self.now = 1000.0
        self.lock = threading.Lock()

    def clock(self) -> float:
        with self.lock:
            return self.now

    def sleep(self, seconds: float) -> None:
        assert seconds > 0
        with self.lock:
            self.now += seconds


class SlowCheckLimiter(TokenLimiter):
    """Lets other threads run between the check and the booking, so a missing lock shows."""

    def _fits(self, tokens: int) -> bool:
        fits = super()._fits(tokens)
        time.sleep(0.0005)
        return fits


class LimiterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.time = FakeTime()

    def limiter(self, tokens: int = 8000, requests: int = 30) -> TokenLimiter:
        return TokenLimiter(tokens, requests, clock=self.time.clock, sleep=self.time.sleep)

    def elapsed(self) -> float:
        return self.time.now - 1000.0

    def test_waits_until_the_window_has_room(self) -> None:
        limiter = self.limiter()
        limiter.acquire(5000)
        self.time.sleep(20)
        limiter.acquire(3000)  # exactly full
        self.assertEqual(self.elapsed(), 20)
        limiter.acquire(1)
        self.assertEqual(self.elapsed(), 60)  # the first call left the window
        limiter.acquire(5000)
        self.assertEqual(self.elapsed(), 80)

    def test_requests_per_minute(self) -> None:
        limiter = self.limiter(requests=2)
        limiter.acquire(1)
        limiter.acquire(1)
        self.assertEqual(self.elapsed(), 0)
        limiter.acquire(1)
        self.assertEqual(self.elapsed(), 60)

    def test_correction_down_frees_budget(self) -> None:
        limiter = self.limiter()
        limiter.settle(limiter.acquire(8000), 1000)
        limiter.acquire(7000)
        self.assertEqual(self.elapsed(), 0)

    def test_correction_up_takes_budget(self) -> None:
        limiter = self.limiter()
        limiter.settle(limiter.acquire(1000), 9000)  # even above the whole budget
        limiter.acquire(1)
        self.assertEqual(self.elapsed(), 60)

    def test_correction_reaches_a_waiting_caller(self) -> None:
        limiter = self.limiter()
        first = limiter.acquire(8000)
        advance = self.time.sleep

        def sleep(seconds: float) -> None:
            advance(seconds)
            limiter.settle(first, 100)

        limiter._sleep = sleep
        limiter.acquire(7000)
        self.assertEqual(self.elapsed(), 1)

    def test_request_above_the_whole_budget_raises_at_once(self) -> None:
        limiter = self.limiter()
        with self.assertRaisesRegex(RequestTooLarge, "8001 tokens.*8000 per minute"):
            limiter.acquire(8001)
        self.assertEqual((self.elapsed(), limiter.used()), (0, 0))
        limiter.acquire(8000)

    def test_threads_never_pass_the_budget_in_any_window(self) -> None:
        limiter = SlowCheckLimiter(8000, 5, clock=self.time.clock, sleep=self.time.sleep)
        grants = []

        def work(tokens: int) -> None:
            for _ in range(5):
                grants.append(limiter.acquire(tokens))

        threads = [threading.Thread(target=work, args=(500 * n,), daemon=True) for n in range(1, 9)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        self.assertEqual(len(grants), 40)
        for start in grants:
            window = [g.tokens for g in grants if start.at <= g.at < start.at + 60]
            self.assertLessEqual(sum(window), 8000)
            self.assertLessEqual(len(window), 5)

    def test_bad_budget(self) -> None:
        for budget in ((0, 1), (1, 0)):
            with self.subTest(budget), self.assertRaises(ValueError):
                TokenLimiter(*budget)


class EstimateTest(unittest.TestCase):
    def estimate(self, text: str) -> int:
        """The prompt part only."""
        return estimate_tokens(ChatRequest("m", [{"role": "user", "content": text}], max_tokens=100)) - 100

    def test_not_below_real_counts_for_words(self) -> None:
        # Prompt tokens that qwen2.5-coder:0.5b reported on 2026-12-28, chat template included.
        self.assertGreaterEqual(self.estimate("In one sentence: what is the band gap of a semiconductor?"), 42)

    def test_numbers_count_almost_byte_by_byte(self) -> None:
        # The same model reported 426 for this one; the rule stays within 10%.
        text = "SiO2 0.123456 0.654321 0.111111 90.000 120.000 TiO2 3.2 eV 4.593 2.959 " * 6
        self.assertAlmostEqual(self.estimate(text), 426, delta=43)


if __name__ == "__main__":
    unittest.main()
