"""D-03: chat over one WebSocket, answers streamed back as JSON frames.

Run:  uvicorn --app-dir drills 03_ws:app --port 8001   (or: python drills/03_ws.py)
Try:  python -m websockets ws://localhost:8001/ws   then type {"question": "hi"}

Frames: {"type": "token", "data": "..."} ... {"type": "end"}   or   {"type": "error", "data": "..."}
"""

import json
import logging

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from _llm import CHAT_MODEL, async_client

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("ws")
app = FastAPI()


async def generate_tokens(question: str):
    stream = await async_client().responses.create(model=CHAT_MODEL, input=question, stream=True)
    try:
        async for event in stream:
            if event.type == "response.output_text.delta":
                yield event.delta
    finally:
        await stream.close()


def parse_question(raw: str) -> str | None:
    try:
        message = json.loads(raw)
    except json.JSONDecodeError:
        return None
    question = message.get("question") if isinstance(message, dict) else None
    return question.strip() if isinstance(question, str) and question.strip() else None


@app.websocket("/ws")
async def chat(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            question = parse_question(await websocket.receive_text())
            if question is None:
                await websocket.send_json({"type": "error", "data": 'expected {"question": "<non-empty text>"}'})
                continue
            try:
                async for token in generate_tokens(question):
                    await websocket.send_json({"type": "token", "data": token})
            except WebSocketDisconnect:
                raise
            except Exception:
                log.exception("generation failed")
                await websocket.send_json({"type": "error", "data": "generation failed"})
                continue
            await websocket.send_json({"type": "end"})
    except WebSocketDisconnect:
        log.info("client disconnected")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, port=8001)
