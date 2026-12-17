import asyncio
import functools
import random
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

RETRYABLE_EXCEPTIONS = (TimeoutError, ConnectionError)
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
NON_RETRYABLE_CODES = {"insufficient_quota", "context_length_exceeded", "content_filter"}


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

    def decorate(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            for attempt in range(attempts):
                try:
                    return await func(*args, **kwargs)
                except Exception as exc:
                    if attempt == attempts - 1 or not is_retryable(exc):
                        raise
                    delay = retry_after_seconds(exc)
                    if delay is None:
                        delay = rand(0, min(max_delay, base * 2**attempt))
                    await sleep(delay)

        return wrapper

    return decorate(fn) if fn is not None else decorate
