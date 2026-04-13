"""Token-bucket rate limiter for API calls."""

from __future__ import annotations

import threading
import time


class RateLimiter:
    """Token-bucket rate limiter.

    Args:
        max_calls: Maximum number of calls allowed per period.
        period: Time period in seconds.
    """

    def __init__(self, max_calls: int = 15, period: float = 60.0):
        self.max_calls = max_calls
        self.period = period
        self.tokens = float(max_calls)
        self.last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """Block until a token is available."""
        while True:
            with self._lock:
                self._refill()
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                wait_time = self.period / self.max_calls
            time.sleep(wait_time)

    def _refill(self) -> None:
        """Refill tokens based on elapsed time."""
        now = time.monotonic()
        elapsed = now - self.last_refill
        new_tokens = elapsed * (self.max_calls / self.period)
        self.tokens = min(self.max_calls, self.tokens + new_tokens)
        self.last_refill = now
