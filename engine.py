"""The broker: job lifecycle, placement, node launches and the idle reaper.

Simulated time moves in TICK_SECONDS steps. Each tick, in order:
  1. finish jobs whose simulated end has passed
  2. pick up node changes from the provider (ready / failed)
  3. place queued jobs on ready nodes (order from the scheduling policy)
  4. launch nodes for jobs that are still waiting
  5. reap nodes idle for more than idle_minutes

Security: a node carries the tag of the team whose jobs run on it, and only that team's jobs
can join it. The tag is cleared when the node empties (assumption: wiping data is instant).

Every public method runs in one SQLite transaction, so a crash never leaves half a step saved.
"""

import hashlib
import json
import threading

from cost import cost_report
from constants import (
    BACKOFF_SECONDS,
    DEFAULT_IDLE_MINUTES,
    DEFAULT_START,
    MAX_NODES,
    NODE_TYPES,
    TICK_SECONDS,
    JobState,
    to_ts,
)
from node_provider import CapacityUnavailable, NodeLimitReached, NodeProvider
from scheduling import SchedulingStrategy
from store import Store

ALIVE = ("launching", "ready")


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


class Engine:
    def __init__(self, store: Store, provider: NodeProvider, policy: SchedulingStrategy,
                 idle_minutes: int = DEFAULT_IDLE_MINUTES, start: str = DEFAULT_START):
        self.store = store
        self.provider = provider
        self.policy = policy
        self.idle_seconds = idle_minutes * 60
        # One lock around every read and write: API requests run on several threads but share one
        # SQLite connection. Re-entrant because write methods call read methods.
        self.lock = threading.RLock()
        with self.store:
            if self.store.get_meta("clock") is None:   # first run; after a restart the saved clock is kept
                self.store.set_meta("clock", to_ts(start))

    # ------------------------------------------------------------------ clock
    @property
    def now(self) -> int:
        with self.lock:
            return int(self.store.get_meta("clock"))

    def advance_to(self, target: int):
        """Move the simulated clock forward to `target`, running one tick per simulated minute."""
        while self.now < target:
            with self.lock, self.store:
                self.store.set_meta("clock", min(self.now + TICK_SECONDS, target))
                self._tick()

    def tick(self):
        """Run one step at the current time without moving the clock."""
        with self.lock, self.store:
            self._tick()

    # ------------------------------------------------------------------ jobs API
    def submit(self, req: dict, idempotency_key: str) -> tuple[dict, bool]:
        """Returns (job, created). The same key with the same request returns the same job."""
        request_hash = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()
        with self.lock, self.store:
            existing = self.store.one("SELECT * FROM jobs WHERE idempotency_key = ?", idempotency_key)
            if existing:
                if existing["request_hash"] != request_hash:
                    raise Conflict("idempotency key reused with a different request")
                return existing, False

            job_id = self.store.next_id("job_counter", "job")
            seq = int(self.store.get_meta("job_counter"))
            self.store.run(
                "INSERT INTO jobs (id, seq, idempotency_key, request_hash, team, gpus, estimated_minutes,"
                " priority, state, submitted_at, sim_actual_minutes, sim_outcome)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                job_id, seq, idempotency_key, request_hash, req["team"], req["gpus"],
                req["estimated_minutes"], req.get("priority", "normal"), JobState.QUEUED.value,
                self.now, req.get("sim_actual_minutes"),
                req.get("sim_outcome") or JobState.SUCCEEDED.value,
            )
            self._tick()   # place it now if a node has room
            return self.get_job(job_id), True

    def get_job(self, job_id: str) -> dict:
        with self.lock:
            job = self.store.one("SELECT * FROM jobs WHERE id = ?", job_id)
        if job is None:
            raise NotFound(f"job {job_id} not found")
        return job

    def cancel(self, job_id: str) -> dict:
        return self._end_job(job_id, JobState.CANCELLED, allowed=(JobState.QUEUED, JobState.RUNNING))

    def complete(self, job_id: str, outcome: str) -> dict:
        if outcome not in (JobState.SUCCEEDED.value, JobState.FAILED.value):
            raise ValueError("outcome must be succeeded or failed")
        return self._end_job(job_id, JobState(outcome), allowed=(JobState.RUNNING,))

    def _end_job(self, job_id, new_state, allowed):
        with self.lock, self.store:
            job = self.get_job(job_id)
            if job["state"] not in {s.value for s in allowed}:
                raise Conflict(f"job {job_id} is {job['state']}")
            self._finish(job, new_state.value, self.now)
            self._tick()   # freed GPUs can be used straight away
            return self.get_job(job_id)

    # ------------------------------------------------------------------ one step
    def _tick(self):
        now = self.now
        for job in self.store.all(
            "SELECT * FROM jobs WHERE state = 'running' AND sim_end_at <= ? ORDER BY sim_end_at, seq", now
        ):
            self._finish(job, job["sim_outcome"], job["sim_end_at"])
        self._sync_nodes(now)
        waiting, blocker = self._place_jobs(now)
        # An overdue job that could not be placed also gets the next node launch to itself.
        self._launch_nodes(waiting[: waiting.index(blocker) + 1] if blocker else waiting, now)
        self._reap(now)

    def _finish(self, job: dict, state: str, at: int):
        self.store.run("UPDATE jobs SET state = ?, ended_at = ? WHERE id = ?", state, at, job["id"])
        if job["node_id"] and job["state"] == JobState.RUNNING.value:
            busy = self.store.one(
                "SELECT COUNT(*) AS n FROM jobs WHERE node_id = ? AND state = 'running'", job["node_id"]
            )["n"]
            if busy == 0:   # node is empty: clear the team tag and start the idle clock
                self.store.run(
                    "UPDATE nodes SET team = NULL, idle_since = ? WHERE id = ? AND state = 'ready'",
                    at, job["node_id"],
                )

    def _sync_nodes(self, now: int):
        for node in self.store.all("SELECT * FROM nodes WHERE state = 'launching'"):
            state, at = self.provider.status(node["id"], now)
            if state == "ready":
                self.store.run(
                    "UPDATE nodes SET state = 'ready', ready_at = ?, idle_since = ? WHERE id = ?",
                    at, at, node["id"],
                )
            elif state in ("failed", "terminated"):
                # The job it was launched for is still queued; step 4 launches again.
                self.store.run("UPDATE nodes SET state = 'failed', ended_at = ? WHERE id = ?", at, node["id"])

    def _free_gpus(self) -> dict[str, dict]:
        """Ready nodes with their free GPUs and team tag."""
        nodes = {n["id"]: n for n in self.store.all("SELECT * FROM nodes WHERE state = 'ready'")}
        for n in nodes.values():
            n["free"] = n["gpus"]
        for row in self.store.all(
            "SELECT node_id, SUM(gpus) AS used FROM jobs WHERE state = 'running' GROUP BY node_id"
        ):
            if row["node_id"] in nodes:
                nodes[row["node_id"]]["free"] -= row["used"]
        return nodes

    def _place_jobs(self, now: int) -> tuple[list[dict], dict | None]:
        """Place queued jobs in policy order.

        Returns the jobs still waiting (in that order) and the overdue job that blocked the rest, if any.
        """
        queued = self.store.all("SELECT * FROM jobs WHERE state = 'queued'")
        nodes = self._free_gpus()
        running_gpus = {
            r["team"]: r["gpus"]
            for r in self.store.all("SELECT team, SUM(gpus) AS gpus FROM jobs WHERE state = 'running' GROUP BY team")
        }
        waiting, blocker = [], None
        while queued:
            job = self.policy.pick(queued, running_gpus, now)
            queued.remove(job)
            node = None if blocker else self._best_fit(job, nodes.values())
            if node is None:
                waiting.append(job)
                if blocker is None and self.policy.blocks_others(job, now):
                    blocker = job
                continue
            node["free"] -= job["gpus"]
            node["team"] = job["team"]
            running_gpus[job["team"]] = running_gpus.get(job["team"], 0) + job["gpus"]
            sim_end = now + job["sim_actual_minutes"] * 60 if job["sim_actual_minutes"] is not None else None
            self.store.run(
                "UPDATE jobs SET state = 'running', started_at = ?, node_id = ?, sim_end_at = ? WHERE id = ?",
                now, node["id"], sim_end, job["id"],
            )
            self.store.run("UPDATE nodes SET team = ?, idle_since = NULL WHERE id = ?", job["team"], node["id"])
        return waiting, blocker

    @staticmethod
    def _best_fit(job: dict, nodes) -> dict | None:
        """The node with the least free space that fits, tagged to this team or untagged."""
        fits = [n for n in nodes if n["free"] >= job["gpus"] and n["team"] in (None, job["team"])]
        return min(fits, key=lambda n: (n["free"], n["id"]), default=None)

    def _launch_nodes(self, waiting: list[dict], now: int):
        """Launch nodes for waiting jobs that no launching node will cover."""
        launching = self.store.all("SELECT * FROM nodes WHERE state = 'launching'")
        running_gpus = {
            r["team"]: r["gpus"]
            for r in self.store.all("SELECT team, SUM(gpus) AS gpus FROM jobs WHERE state = 'running' GROUP BY team")
        }
        planned = {n["id"]: n["gpus"] for n in launching}   # room left on launching nodes, virtually
        alive = len(launching) + self.store.one("SELECT COUNT(*) AS n FROM nodes WHERE state = 'ready'")["n"]
        uncovered = []
        for job in waiting:
            node = next((n for n in launching
                         if n["launched_for"] == job["team"] and planned[n["id"]] >= job["gpus"]), None)
            if node:
                planned[node["id"]] -= job["gpus"]
            else:
                uncovered.append(job)

        for i, job in enumerate(uncovered):
            if job is None:
                continue
            if alive >= MAX_NODES:
                if not self._reclaim_idle_node(now):
                    return
                alive -= 1
            # Size the node to this team's uncovered demand, so a burst of small jobs shares one node.
            # Node slots are capped: once half are used, a busy team (4+ GPUs running or waiting)
            # gets the largest type, so a burst does not fill the cap with 1-GPU nodes.
            demand = sum(j["gpus"] for j in uncovered[i:] if j and j["team"] == job["team"])
            busy_team = demand + running_gpus.get(job["team"], 0) >= 4
            want = 8 if alive >= MAX_NODES // 2 and busy_team else max(job["gpus"], min(demand, 8))
            node_id, node_gpus = self._try_launch(want, job["gpus"], now)
            if node_id is None:
                continue
            alive += 1
            free = node_gpus
            for k in range(i, len(uncovered)):   # mark the team's jobs this node will cover
                j = uncovered[k]
                if j and j["team"] == job["team"] and j["gpus"] <= free:
                    free -= j["gpus"]
                    uncovered[k] = None
            self.store.run(
                "INSERT INTO nodes (id, type, gpus, state, launched_for, launched_at) VALUES (?, ?, ?, 'launching', ?, ?)",
                node_id, self._type_name(node_gpus), node_gpus, job["team"], now,
            )

    def _try_launch(self, want_gpus: int, min_gpus: int, now: int) -> tuple[str | None, int]:
        """Try the smallest type with >= want_gpus, then larger ones, then smaller ones that still fit."""
        sizes = sorted(NODE_TYPES.items(), key=lambda kv: kv[1][0])
        order = [t for t in sizes if t[1][0] >= want_gpus] + \
                [t for t in reversed(sizes) if min_gpus <= t[1][0] < want_gpus]
        for name, (gpus, _price) in order:
            backoff = self.store.one("SELECT until FROM backoff WHERE type = ?", name)
            if backoff and backoff["until"] > now:
                continue
            try:
                return self.provider.launch_node(name, now), gpus
            except CapacityUnavailable:
                self.store.run("INSERT OR REPLACE INTO backoff VALUES (?, ?)", name, now + BACKOFF_SECONDS)
            except NodeLimitReached:
                break
        return None, 0

    @staticmethod
    def _type_name(gpus: int) -> str:
        return next(name for name, (g, _) in NODE_TYPES.items() if g == gpus)

    def _reclaim_idle_node(self, now: int) -> bool:
        """At the node cap, give back the longest-idle empty node to make room for a launch."""
        node = self.store.one(
            "SELECT * FROM nodes WHERE state = 'ready' AND idle_since IS NOT NULL ORDER BY idle_since, id LIMIT 1"
        )
        if node is None:
            return False
        self._terminate(node["id"], now)
        return True

    def _reap(self, now: int):
        for node in self.store.all(
            "SELECT * FROM nodes WHERE state = 'ready' AND idle_since IS NOT NULL AND ? - idle_since > ?",
            now, self.idle_seconds,
        ):
            self._terminate(node["id"], now)

    def _terminate(self, node_id: str, now: int):
        self.provider.terminate_node(node_id, now)
        self.store.run("UPDATE nodes SET state = 'terminated', ended_at = ? WHERE id = ?", now, node_id)

    # ------------------------------------------------------------------ read views
    def list_jobs(self, state: str | None = None, team: str | None = None, limit: int = 100) -> list[dict]:
        with self.lock:
            return self._list_jobs(state, team, limit)

    def _list_jobs(self, state, team, limit):
        sql, args = "SELECT * FROM jobs WHERE 1 = 1", []
        if state:
            sql, args = sql + " AND state = ?", args + [state]
        if team:
            sql, args = sql + " AND team = ?", args + [team]
        return self.store.all(sql + " ORDER BY seq LIMIT ?", *args, limit)

    def queue(self) -> list[dict]:
        """Queued jobs in the order the policy would try them right now."""
        with self.lock:
            return self._queue()

    def _queue(self) -> list[dict]:
        queued = self.store.all("SELECT * FROM jobs WHERE state = 'queued'")
        running_gpus = {
            r["team"]: r["gpus"]
            for r in self.store.all("SELECT team, SUM(gpus) AS gpus FROM jobs WHERE state = 'running' GROUP BY team")
        }
        ordered = []
        while queued:
            job = self.policy.pick(queued, running_gpus, self.now)
            queued.remove(job)
            ordered.append(job)
        return ordered

    def cost(self, start: int | None = None, end: int | None = None) -> dict:
        with self.lock:
            return cost_report(self.store, self.now, start, end)

    def nodes(self, include_ended: bool = False) -> list[dict]:
        with self.lock:
            return self._nodes(include_ended)

    def _nodes(self, include_ended: bool) -> list[dict]:
        nodes = self.store.all("SELECT * FROM nodes ORDER BY launched_at, id")
        if not include_ended:
            nodes = [n for n in nodes if n["state"] in ALIVE]
        free = self._free_gpus()
        for n in nodes:
            n["free_gpus"] = free[n["id"]]["free"] if n["id"] in free else None
        return nodes
