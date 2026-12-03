"""SQLite persistence. Every piece of state lives here, so a restart loses nothing.

The engine has no in-memory queue: the queue is just the jobs whose state is 'queued'.
Times are stored as unix seconds of the simulated clock.
"""

import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    seq INTEGER NOT NULL,                -- submission order, a stable FIFO tiebreak
    idempotency_key TEXT UNIQUE NOT NULL,
    request_hash TEXT NOT NULL,
    team TEXT NOT NULL,
    gpus INTEGER NOT NULL,
    estimated_minutes INTEGER NOT NULL,
    priority TEXT NOT NULL,
    state TEXT NOT NULL,
    submitted_at INTEGER NOT NULL,
    started_at INTEGER,
    ended_at INTEGER,
    node_id TEXT,
    sim_actual_minutes INTEGER,          -- simulation only: when the clock ends the job
    sim_outcome TEXT,                    -- simulation only: how it ends
    sim_end_at INTEGER                   -- started_at + sim_actual_minutes
);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs (state);

-- The broker's view of nodes.
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    gpus INTEGER NOT NULL,
    state TEXT NOT NULL,                 -- launching | ready | failed | terminated
    team TEXT,                           -- security tag: the team whose jobs run on it now
    launched_for TEXT,                   -- team it was launched for (planning only)
    launched_at INTEGER NOT NULL,
    ready_at INTEGER,
    idle_since INTEGER,
    ended_at INTEGER
);
CREATE INDEX IF NOT EXISTS nodes_state ON nodes (state);

-- After CapacityUnavailable, don't try this node type again until 'until'.
CREATE TABLE IF NOT EXISTS backoff (type TEXT PRIMARY KEY, until INTEGER NOT NULL);

-- The fake provider's own state (a real provider would keep this on its side).
CREATE TABLE IF NOT EXISTS provider_nodes (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    launched_at INTEGER NOT NULL,
    ready_at INTEGER NOT NULL,
    never_ready INTEGER NOT NULL,
    terminated_at INTEGER
);
CREATE TABLE IF NOT EXISTS provider_outages (type TEXT PRIMARY KEY, until INTEGER NOT NULL);
"""


class Store:
    def __init__(self, path: str):
        # check_same_thread=False: the API serialises access with a lock.
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self._depth = 0

    def close(self):
        self.conn.close()

    # One transaction per engine step or API call: all of it is saved, or none of it.
    def __enter__(self):
        if self._depth == 0:
            self.conn.execute("BEGIN")
        self._depth += 1
        return self

    def __exit__(self, exc_type, exc, tb):
        self._depth -= 1
        if self._depth == 0:
            self.conn.execute("ROLLBACK" if exc_type else "COMMIT")

    # --- helpers ---
    def all(self, sql: str, *args) -> list[dict]:
        return [dict(r) for r in self.conn.execute(sql, args)]

    def one(self, sql: str, *args) -> dict | None:
        row = self.conn.execute(sql, args).fetchone()
        return dict(row) if row else None

    def run(self, sql: str, *args):
        self.conn.execute(sql, args)

    def get_meta(self, key: str, default=None):
        row = self.one("SELECT value FROM meta WHERE key = ?", key)
        return row["value"] if row else default

    def set_meta(self, key: str, value):
        self.run("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", key, str(value))

    def next_id(self, counter: str, prefix: str) -> str:
        n = int(self.get_meta(counter, 0)) + 1
        self.set_meta(counter, n)
        return f"{prefix}-{n}"
