"""D-15: token-bucket rate limiter.

Tokens refill continuously at refill_rate per second up to capacity. A request takes tokens or is refused
(try_acquire) or waits (acquire). Bursts up to capacity are allowed, and the long-run rate is refill_rate.

Tokens per minute when the token count is only known afterwards: reserve an estimate before the call (prompt
tokens counted locally plus max_tokens), then settle the difference after it returns, giving back unused tokens or
taking extra (going negative is fine and just delays the next caller). Also read the provider's
x-ratelimit-remaining-* headers to correct drift.
"""

import asyncio
import time


class TokenBucket:
    def __init__(self, capacity: float, refill_rate: float, clock=time.monotonic):
        if capacity <= 0 or refill_rate <= 0:
            raise ValueError("capacity and refill_rate must be positive")
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.clock = clock
        self._tokens = float(capacity)
        self._updated = clock()

    def _refill(self) -> None:
        now = self.clock()
        self._tokens = min(self.capacity, self._tokens + (now - self._updated) * self.refill_rate)
        self._updated = now

    def try_acquire(self, tokens: float = 1) -> bool:
        self._refill()
        if self._tokens + 1e-9 >= tokens:
            self._tokens -= tokens
            return True
        return False

    async def acquire(self, tokens: float = 1) -> None:
        if tokens > self.capacity:
            raise ValueError("request is larger than the bucket")
        while not self.try_acquire(tokens):
            await asyncio.sleep((tokens - self._tokens) / self.refill_rate)


if __name__ == "__main__":

    async def main():
        bucket = TokenBucket(capacity=5, refill_rate=2)
        start = time.monotonic()
        for i in range(12):
            await bucket.acquire()
            print(f"request {i:2d} at {time.monotonic() - start:5.2f}s")

    asyncio.run(main())
