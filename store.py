"""SQLite persistence. Every piece of state lives here, so a restart loses nothing.

The engine has no in-memory queue: the queue is just the jobs whose state is 'queued'.
Times are stored as unix seconds of the simulated clock.
  e.g. 2025-03-03T00:00:00Z is stored as 1740960000; one minute later is 1740960060.
"""

import sqlite3

SCHEMA = """
-- Small key/value table for single values that must survive a restart.
--   e.g. ('clock', '1740960060')        the simulated time
--        ('job_counter', '42')          last job number, so the next job is job-43
--        ('provider_draws', '17')       how many random numbers the provider has used
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

-- One row per submitted job, from queued to finished. Example row while running:
--   id='job-7', seq=7, team='vision', gpus=2, estimated_minutes=30, priority='normal',
--   state='running', submitted_at=1740960000, started_at=1740960480, node_id='node-3',
--   sim_actual_minutes=20, sim_outcome='succeeded', sim_end_at=1740961680 (started_at + 20 min)
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    seq INTEGER NOT NULL,                -- submission order, a stable FIFO tiebreak
    idempotency_key TEXT UNIQUE NOT NULL,  -- UNIQUE: the database itself refuses a second job with the same key
    request_hash TEXT NOT NULL,          -- hash of the request body: same key + different body = 409
    team TEXT NOT NULL,
    gpus INTEGER NOT NULL,
    estimated_minutes INTEGER NOT NULL,
    priority TEXT NOT NULL,
    state TEXT NOT NULL,                 -- queued | running | succeeded | failed | cancelled
    submitted_at INTEGER NOT NULL,
    started_at INTEGER,                  -- NULL while queued
    ended_at INTEGER,                    -- NULL until finished
    node_id TEXT,                        -- NULL while queued
    sim_actual_minutes INTEGER,          -- simulation only: when the clock ends the job
    sim_outcome TEXT,                    -- simulation only: how it ends
    sim_end_at INTEGER                   -- started_at + sim_actual_minutes
);
-- Index: "SELECT ... WHERE state = 'queued'" runs every tick, so make it fast.
CREATE INDEX IF NOT EXISTS jobs_state ON jobs (state);

-- The broker's view of nodes. Example life of one node:
--   00:00 launched for team 'nlp'      state='launching', launched_for='nlp', team=NULL
--   00:06 provider says ready          state='ready', ready_at=00:06, idle_since=00:06
--   00:06 an nlp job is placed on it   team='nlp', idle_since=NULL
--   01:06 the job ends, node is empty  team=NULL, idle_since=01:06   (any team may use it now)
--   01:17 idle > 10 min, reaped        state='terminated', ended_at=01:17
CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,                  -- gpu-s | gpu-m | gpu-l
    gpus INTEGER NOT NULL,               -- 1 | 4 | 8
    state TEXT NOT NULL,                 -- launching | ready | failed | terminated
    team TEXT,                           -- security tag: the team whose jobs run on it now
    launched_for TEXT,                   -- team it was launched for (planning only)
    launched_at INTEGER NOT NULL,
    ready_at INTEGER,
    idle_since INTEGER,                  -- NULL while any job runs on it
    ended_at INTEGER
);
CREATE INDEX IF NOT EXISTS nodes_state ON nodes (state);

-- After CapacityUnavailable, don't try this node type again until 'until'.
--   e.g. ('gpu-l', 1740960300): no gpu-l launches until 5 minutes after the failure.
CREATE TABLE IF NOT EXISTS backoff (type TEXT PRIMARY KEY, until INTEGER NOT NULL);

-- The fake provider's own state (a real provider would keep this on its side).
-- never_ready=1 marks the ~3% of launches that will be reported failed at launched_at + 15 min.
CREATE TABLE IF NOT EXISTS provider_nodes (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    launched_at INTEGER NOT NULL,
    ready_at INTEGER NOT NULL,           -- decided at launch: launched_at + 4..8 minutes
    never_ready INTEGER NOT NULL,        -- 0 or 1
    terminated_at INTEGER
);
-- An ongoing capacity outage per node type: e.g. ('gpu-m', <until>) = every gpu-m launch fails until then.
CREATE TABLE IF NOT EXISTS provider_outages (type TEXT PRIMARY KEY, until INTEGER NOT NULL);
"""


class Store:
    def __init__(self, path: str):
        # path is a file ("broker.db") or ":memory:" (tests and replay: nothing written to disk).
        # check_same_thread=False: the API serialises access with a lock.
        # isolation_level=None: sqlite3 does not open transactions by itself; we do it in __enter__.
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row  # rows can be read by column name: row["team"]
        self.conn.executescript(SCHEMA)  # "IF NOT EXISTS": on restart the existing tables are kept
        self._depth = 0  # how many nested "with store:" blocks are open

    def close(self):
        self.conn.close()

    # One transaction per engine step or API call: all of it is saved, or none of it.
    #
    # Nesting is allowed and only the outermost block commits:
    #     with store:            # depth 0 -> 1: BEGIN
    #         ...
    #         with store:        # depth 1 -> 2: nothing
    #             ...
    #                            # depth 2 -> 1: nothing
    #                            # depth 1 -> 0: COMMIT (or ROLLBACK if an exception was raised)
    # e.g. Engine.submit opens a transaction and calls helpers that open their own; it is still one commit.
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
    # all(): every row as a plain dict.
    #   store.all("SELECT id, team FROM jobs WHERE state = ?", "queued")
    #   -> [{"id": "job-1", "team": "nlp"}, {"id": "job-4", "team": "vision"}]
    def all(self, sql: str, *args) -> list[dict]:
        return [dict(r) for r in self.conn.execute(sql, args)]

    # one(): the first row, or None if there is none.
    #   store.one("SELECT * FROM jobs WHERE id = ?", "job-1") -> {"id": "job-1", ...}
    #   store.one("SELECT * FROM jobs WHERE id = ?", "nope")  -> None
    def one(self, sql: str, *args) -> dict | None:
        row = self.conn.execute(sql, args).fetchone()
        return dict(row) if row else None

    # run(): a statement with no result (INSERT / UPDATE / DELETE).
    def run(self, sql: str, *args):
        self.conn.execute(sql, args)

    # get_meta / set_meta: read and write the meta table. Values come back as strings.
    #   store.set_meta("clock", 1740960060)
    #   store.get_meta("clock")         -> "1740960060"   (callers wrap it in int())
    #   store.get_meta("missing", 0)    -> 0
    def get_meta(self, key: str, default=None):
        row = self.one("SELECT value FROM meta WHERE key = ?", key)
        return row["value"] if row else default

    def set_meta(self, key: str, value):
        self.run("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", key, str(value))

    # next_id: a readable id from a saved counter, so ids keep counting after a restart.
    #   counter at 6:  next_id("job_counter", "job") -> "job-7", and the counter is now 7
    def next_id(self, counter: str, prefix: str) -> str:
        n = int(self.get_meta(counter, 0)) + 1
        self.set_meta(counter, n)
        return f"{prefix}-{n}"
