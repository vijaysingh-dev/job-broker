"""D-02: stream model tokens over HTTP as server-sent events.

Run:  uvicorn --app-dir drills 02_sse:app --port 8000   (or: python drills/02_sse.py)
Try:  curl -N "localhost:8000/stream?q=explain+TCP+in+3+lines"
"""

import asyncio
import logging

from fastapi import FastAPI, Query
from fastapi.responses import StreamingResponse

from _llm import CHAT_MODEL, async_client

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("sse")
app = FastAPI()


async def generate_tokens(question: str):
    stream = await async_client().responses.create(model=CHAT_MODEL, input=question, stream=True)
    try:
        async for event in stream:
            if event.type == "response.output_text.delta":
                yield event.delta
    finally:
        await stream.close()


def sse(data: str, event: str | None = None) -> str:
    lines = [f"event: {event}"] if event else []
    lines += [f"data: {line}" for line in data.split("\n")]
    return "\n".join(lines) + "\n\n"


@app.get("/stream")
async def stream(q: str = Query(min_length=1, max_length=2000)):
    async def events():
        tokens = generate_tokens(q)
        try:
            async for token in tokens:
                yield sse(token)
            yield sse("", event="end")
        except asyncio.CancelledError:
            log.info("client disconnected, closing the model stream")
            raise
        except Exception:
            log.exception("generation failed")
            yield sse("generation failed", event="error")
        finally:
            await tokens.aclose()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, port=8000)
