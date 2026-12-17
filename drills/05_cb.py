import asyncio
import functools
import random
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

RETRYABLE_EXCEPTIONS = (TimeoutError, ConnectionError)
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
NON_RETRYABLE_CODES = {"insufficient_quota", "context_length_exceeded", "content_filter"}


class CircuitOpenError(Exception):
    pass


class CircuitBreaker:
    def __init__(self, threshold, cooldown, clock=time.monotonic):
        self.threshold = threshold
        self.cooldown = cooldown
        self.clock = clock

        self._failures = 0
        self._opened_at = None

    @property
    def state(self):
        if self._opened_at is None:
            return "closed"
        if self.clock() - self._opened_at < self.cooldown:
            return "open"
        return "half_open"

    @property
    def is_open(self):
        return self.state == "open"

    def record(self, ok=False):
        if ok:
            self._failures = 0
            self._opened_at = None
            return

        if self.state == "half_open":
            self._opened_at = self.clock()
            return

        self._failures += 1
        if self._failures >= self.threshold:
            self._failures = 0
            self._opened_at = self.clock()


def is_retryable(exc: BaseException) -> bool:
    if getattr(exc, "code", None) in NON_RETRYABLE_CODES:
        return False
    if isinstance(exc, RETRYABLE_EXCEPTIONS):
        return True
    return getattr(exc, "status_code", None) in RETRYABLE_STATUS_CODES


def retry_after_seconds(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    value = getattr(response, "headers", {}).get("Retry-After") if response is not None else None
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        return max(0.0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError):
        return None


def with_retry(fn=None, *, attempts=3, base=0.5, max_delay=10.0, sleep=asyncio.sleep, rand=random.uniform):
    if attempts < 1:
        raise ValueError("attempts must be >= 1")

    cb = CircuitBreaker(3, 10)

    def decorate(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            for attempt in range(attempts):
                if cb.is_open:
                    raise CircuitOpenError(f"{func.__name__}: circuit open, failing fast")
                try:
                    response = await func(*args, **kwargs)
                except Exception as exc:
                    if not is_retryable(exc):
                        raise
                    cb.record(ok=False)
                    if attempt == attempts - 1:
                        raise
                    delay = retry_after_seconds(exc)
                    if delay is None:
                        delay = rand(0, min(max_delay, base * 2**attempt))
                    await sleep(delay)
                else:
                    cb.record(ok=True)
                    return response

        return wrapper

    return decorate(fn) if fn is not None else decorate
