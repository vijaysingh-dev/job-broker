"""D-16: embed many chunks in batches with bounded concurrency.

Run:  python drills/16_batching.py          (fake embedder, shows the timing difference)
      python drills/16_batching.py --real   (OpenAI / Azure embeddings)

A semaphore caps the number of requests in flight. gather() keeps results in input order whatever order they finish
in. Each batch retries transient errors on its own, so one bad batch doesn't cancel the others.
"""

import asyncio
import random
import sys
import time

RETRYABLE = (TimeoutError, ConnectionError)


async def embed_all(texts: list[str], embed_batch, batch_size: int, max_concurrency: int, attempts: int = 3):
    semaphore = asyncio.Semaphore(max_concurrency)
    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]

    async def run(batch: list[str]) -> list:
        async with semaphore:
            for attempt in range(attempts):
                try:
                    vectors = await embed_batch(batch)
                    break
                except RETRYABLE:
                    if attempt == attempts - 1:
                        raise
                    await asyncio.sleep(random.uniform(0, 0.1 * 2**attempt))
        if len(vectors) != len(batch):
            raise RuntimeError(f"asked for {len(batch)} vectors, got {len(vectors)}")
        return vectors

    results = await asyncio.gather(*(run(batch) for batch in batches))
    return [vector for batch in results for vector in batch]


async def fake_embed(texts):
    await asyncio.sleep(0.05)
    return [[float(len(t))] for t in texts]


async def real_embed(texts):
    from _llm import EMBED_MODEL, async_client

    response = await async_client().embeddings.create(model=EMBED_MODEL, input=texts)
    return [item.embedding for item in sorted(response.data, key=lambda d: d.index)]


if __name__ == "__main__":
    embed = real_embed if "--real" in sys.argv else fake_embed
    texts = [f"chunk number {i}" for i in range(500)]
    for limit in (1, 8):
        start = time.perf_counter()
        vectors = asyncio.run(embed_all(texts, embed, batch_size=16, max_concurrency=limit))
        print(f"max_concurrency={limit}: {len(vectors)} vectors in {time.perf_counter() - start:.2f}s")
