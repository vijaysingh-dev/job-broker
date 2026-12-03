from fastapi import Header, HTTPException


async def require_idempotency_key(idempotency_key: str | None = Header(default=None)):
    if idempotency_key is None or not idempotency_key.strip():
        raise HTTPException(detail="Idempotency-Key header is required", status_code=400)
    return idempotency_key
