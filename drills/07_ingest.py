"""D-07: ingest chunks with ACL groups into pgvector.

Run:  DRILLS_PG_URL=postgresql://user:pass@localhost:5432/db python drills/07_ingest.py

Choices:
- text-embedding-3-large is 3072-dimensional, but pgvector's HNSW and IVFFlat indexes on `vector` stop at 2000
  dimensions. We ask the API for 1536 dimensions (the model is trained so shortened vectors keep most of their
  quality). The alternative is `halfvec(3072)`, which indexes up to 4000 dimensions at half the storage.
- HNSW with cosine distance: OpenAI embeddings are normalised, it needs no training step (IVFFlat needs data first
  to pick its lists), and recall is better at the cost of slower builds and more memory.
- A GIN index on the groups array makes the ACL filter (`groups && user_groups`) cheap.
- Upsert on the chunk id makes a re-run a no-op instead of adding duplicates.
"""

import os

import psycopg

EMBED_DIM = 1536

DDL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id         text PRIMARY KEY,
    text       text   NOT NULL,
    source     text   NOT NULL,
    groups     text[] NOT NULL,
    embedding  vector({dim}) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_groups_gin ON chunks USING gin (groups);
"""

UPSERT = """
INSERT INTO chunks (id, text, source, groups, embedding)
VALUES (%s, %s, %s, %s, %s::vector)
ON CONFLICT (id) DO UPDATE
SET text = EXCLUDED.text, source = EXCLUDED.source, groups = EXCLUDED.groups, embedding = EXCLUDED.embedding
"""


def to_pgvector(values) -> str:
    return "[" + ",".join(map(str, values)) + "]"


def create_schema(conn: psycopg.Connection, dim: int = EMBED_DIM) -> None:
    for statement in DDL.format(dim=dim).split(";"):
        if statement.strip():
            conn.execute(statement)


def ingest(conn: psycopg.Connection, chunks: list[dict], embed_batch, batch_size: int = 16) -> None:
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embed_batch([c["text"] for c in batch])
        if len(vectors) != len(batch):
            raise RuntimeError(f"asked for {len(batch)} embeddings, got {len(vectors)}")
        with conn.cursor() as cur:
            cur.executemany(
                UPSERT,
                [(c["id"], c["text"], c["source"], c["groups"], to_pgvector(v)) for c, v in zip(batch, vectors)],
            )


def openai_embed_batch(texts: list[str]) -> list[list[float]]:
    from _llm import EMBED_MODEL, client

    response = client().embeddings.create(model=EMBED_MODEL, input=texts, dimensions=EMBED_DIM)
    return [item.embedding for item in sorted(response.data, key=lambda d: d.index)]


SAMPLE = [
    ("checkout-oom", "checkout pods restarted with OOMKilled after the 2.3 release", "incidents.md", ["eng"]),
    ("cart-redis", "cart service latency spiked when Redis evicted keys at maxmemory", "incidents.md", ["eng"]),
    ("salary-bands", "salary bands for 2026 are reviewed every March", "hr.md", ["hr"]),
    ("oncall", "the on-call rota swaps every Monday at 10:00 UTC", "handbook.md", ["eng", "hr"]),
    ("deploy", "deploys go through Argo CD; roll back with argocd app rollback", "runbook.md", ["eng"]),
    ("payroll", "payroll runs on the 25th; contact finance for corrections", "hr.md", ["hr", "finance"]),
]


if __name__ == "__main__":
    calls = 0

    def counted(texts):
        global calls
        calls += 1
        return openai_embed_batch(texts)

    chunks = [{"id": i, "text": t, "source": s, "groups": g} for i, t, s, g in SAMPLE]
    with psycopg.connect(os.environ["DRILLS_PG_URL"]) as conn:
        create_schema(conn)
        ingest(conn, chunks, counted, batch_size=4)
        count = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    print(f"embedding API calls: {calls}, rows in table: {count}")
