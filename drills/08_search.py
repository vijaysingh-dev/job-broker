"""D-08: top-k search on pgvector with the ACL filter inside the query.

Run:  DRILLS_PG_URL=... python drills/08_search.py "why did checkout crash?" eng

Fewer than k results: an HNSW scan returns the ef_search nearest candidates and the WHERE clause is applied to
those afterwards. With a selective filter, few or none of them may pass. Fixes: pgvector 0.8+ iterative index
scans (keep scanning until enough rows pass, as set below), a larger ef_search, a partial index or partition per
tenant, or an exact scan when the filter alone is very selective.
"""

import os
import sys

import psycopg

SEARCH = """
SELECT id, text, source, 1 - (embedding <=> %(q)s::vector) AS score
FROM chunks
WHERE groups && %(groups)s::text[]
ORDER BY embedding <=> %(q)s::vector
LIMIT %(k)s
"""


def search(conn: psycopg.Connection, query: str, groups: list[str], k: int, embed_batch) -> list[dict]:
    if k < 1 or not groups:
        return []
    vector = "[" + ",".join(map(str, embed_batch([query])[0])) + "]"
    with conn.transaction():
        conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        rows = conn.execute(SEARCH, {"q": vector, "groups": list(groups), "k": k}).fetchall()
    rows.sort(key=lambda r: r[3], reverse=True)
    return [{"id": r[0], "text": r[1], "source": r[2], "score": float(r[3])} for r in rows]


if __name__ == "__main__":
    import importlib

    sys.path.insert(0, os.path.dirname(__file__))
    embed = importlib.import_module("07_ingest").openai_embed_batch
    question, user_groups = sys.argv[1], sys.argv[2].split(",")
    with psycopg.connect(os.environ["DRILLS_PG_URL"]) as conn:
        for hit in search(conn, question, user_groups, 5, embed):
            print(f"{hit['score']:.3f}  {hit['id']:<14} {hit['text']}")
