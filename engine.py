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

A small story to keep in mind while reading (used in the comments below):
  10:00  nlp submits job-1 (2 GPUs). No node has room -> a 4-GPU node-1 is launched for nlp.
  10:06  node-1 is ready. job-1 is placed on it; node-1 is tagged 'nlp' (2 of 4 GPUs free).
  10:07  vision submits job-2 (1 GPU). node-1 has room, but it is tagged 'nlp' -> launch node-2 for vision.
  10:30  job-1 ends. node-1 is empty: tag cleared, idle clock starts.
  10:41  node-1 has been idle for more than 10 minutes -> terminated.
"""

import hashlib
import json
import threading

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
from cost import cost_report
from node_provider import CapacityUnavailable, NodeLimitReached, NodeProvider
from scheduling import SchedulingStrategy
from store import Store

ALIVE = ("launching", "ready")  # node states that count as "alive" (they cost money)


class NotFound(Exception):
    """The API turns this into 404."""


class Conflict(Exception):
    """The API turns this into 409, e.g. cancelling a job that already finished."""


class Engine:
    def __init__(
        self,
        store: Store,
        provider: NodeProvider,
        policy: SchedulingStrategy,
        idle_minutes: int = DEFAULT_IDLE_MINUTES,
        start: str = DEFAULT_START,
    ):
        self.store = store
        self.provider = provider
        self.policy = policy
        self.idle_seconds = idle_minutes * 60
        # One lock around every read and write: API requests run on several threads but share one
        # SQLite connection. Re-entrant because write methods call read methods
        # (e.g. submit -> get_job: the same thread takes the lock twice, which a plain Lock would deadlock on).
        self.lock = threading.RLock()
        with self.store:
            if self.store.get_meta("clock") is None:  # first run; after a restart the saved clock is kept
                self.store.set_meta("clock", to_ts(start))

    # ------------------------------------------------------------------ clock
    @property
    def now(self) -> int:
        with self.lock:
            return int(self.store.get_meta("clock"))

    # Moves the clock one minute at a time and runs a tick after each move.
    #   now = 10:00, advance_to(10:03)  -> ticks at 10:01, 10:02, 10:03
    #   now = 10:00, advance_to(10:00:30) -> one tick at 10:00:30 (the last step can be shorter)
    # Each minute is its own transaction: if the process dies at 10:02, 10:01 is already saved.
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
    # Idempotency:
    #   submit({team: nlp, gpus: 2, ...}, key "abc")  -> new job-1, created=True
    #   submit({team: nlp, gpus: 2, ...}, key "abc")  -> job-1 again, created=False (a client retry)
    #   submit({team: nlp, gpus: 4, ...}, key "abc")  -> Conflict: same key, different request
    # The body is compared through its hash; json.dumps(sort_keys=True) so key order does not matter.
    def submit(self, req: dict, idempotency_key: str) -> tuple[dict, bool]:
        """Returns (job, created). The same key with the same request returns the same job."""
        request_hash = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()
        with self.lock, self.store:
            existing = self.store.one("SELECT * FROM jobs WHERE idempotency_key = ?", idempotency_key)
            if existing:
                if existing["request_hash"] != request_hash:
                    raise Conflict("idempotency key reused with a different request")
                return existing, False

            job_id = self.store.next_id("job_counter", "job")  # e.g. "job-8"
            seq = int(self.store.get_meta("job_counter"))  # e.g. 8: used for first-come-first-served
            self.store.run(
                "INSERT INTO jobs (id, seq, idempotency_key, request_hash, team, gpus, estimated_minutes,"
                " priority, state, submitted_at, sim_actual_minutes, sim_outcome)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                job_id,
                seq,
                idempotency_key,
                request_hash,
                req["team"],
                req["gpus"],
                req["estimated_minutes"],
                req.get("priority", "normal"),
                JobState.QUEUED.value,
                self.now,
                req.get("sim_actual_minutes"),
                req.get("sim_outcome") or JobState.SUCCEEDED.value,
            )
            self._tick()  # place it now if a node has room
            return self.get_job(job_id), True

    def get_job(self, job_id: str) -> dict:
        with self.lock:
            job = self.store.one("SELECT * FROM jobs WHERE id = ?", job_id)
        if job is None:
            raise NotFound(f"job {job_id} not found")
        return job

    # cancel: allowed while queued or running.  complete: only while running.
    #   cancel(job-1) while queued  -> cancelled (it never used a node)
    #   cancel(job-1) while running -> cancelled, its GPUs are freed at once
    #   cancel(job-1) when finished -> Conflict (409)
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
            self._tick()  # freed GPUs can be used straight away
            return self.get_job(job_id)

    # ------------------------------------------------------------------ one step
    def _tick(self):
        now = self.now
        # Step 1. Finish jobs whose simulated end has passed.
        #   job-1 started 10:06 with sim_actual_minutes=24 -> sim_end_at 10:30 -> finished in the 10:30 tick.
        # ended_at is the exact end time (sim_end_at), not the tick time, so costs are exact.
        for job in self.store.all(
            "SELECT * FROM jobs WHERE state = 'running' AND sim_end_at <= ? ORDER BY sim_end_at, seq", now
        ):
            self._finish(job, job["sim_outcome"], job["sim_end_at"])
        self._sync_nodes(now)  # Step 2
        waiting, blocker = self._place_jobs(now)  # Step 3
        # Step 4. An overdue job that could not be placed also gets the next node launch to itself.
        #   waiting = [job-9 (overdue, blocker), job-12, job-15] -> only job-9 may launch a node.
        #   waiting = [job-12, job-15], no blocker               -> both may.
        self._launch_nodes(waiting[: waiting.index(blocker) + 1] if blocker else waiting, now)
        self._reap(now)  # Step 5

    # Mark a job finished. If it was the last job on its node, the node becomes untagged and idle.
    #   node-1 runs job-1 and job-3 (both nlp). job-1 ends -> job-3 still runs, node stays 'nlp'.
    #   job-3 ends -> no running jobs -> team = NULL, idle_since = job-3's end time.
    # (A queued job has no node, so cancelling it only changes the job row.)
    def _finish(self, job: dict, state: str, at: int):
        self.store.run("UPDATE jobs SET state = ?, ended_at = ? WHERE id = ?", state, at, job["id"])
        if job["node_id"] and job["state"] == JobState.RUNNING.value:
            busy = self.store.one(
                "SELECT COUNT(*) AS n FROM jobs WHERE node_id = ? AND state = 'running'", job["node_id"]
            )["n"]
            if busy == 0:  # node is empty: clear the team tag and start the idle clock
                self.store.run(
                    "UPDATE nodes SET team = NULL, idle_since = ? WHERE id = ? AND state = 'ready'",
                    at,
                    job["node_id"],
                )

    # Step 2. Ask the provider about every node still launching.
    #   node-1 launched 10:00, provider ready_at 10:05:40 -> at the 10:06 tick: state 'ready',
    #   ready_at 10:05:40, idle_since 10:05:40 (it is empty until a job is placed on it).
    #   A never-ready node -> 'failed' at launch + 15 min; nothing ran on it, so nothing else to do.
    def _sync_nodes(self, now: int):
        for node in self.store.all("SELECT * FROM nodes WHERE state = 'launching'"):
            state, at = self.provider.status(node["id"], now)
            if state == "ready":
                self.store.run(
                    "UPDATE nodes SET state = 'ready', ready_at = ?, idle_since = ? WHERE id = ?",
                    at,
                    at,
                    node["id"],
                )
            elif state in ("failed", "terminated"):
                # The job it was launched for is still queued; step 4 launches again.
                self.store.run("UPDATE nodes SET state = 'failed', ended_at = ? WHERE id = ?", at, node["id"])

    # Ready nodes with how many GPUs are free on each.
    #   node-1: gpu-m (4 GPUs), running job-1 (2 GPUs) -> {"node-1": {..., "team": "nlp", "free": 2}}
    #   node-2: gpu-s (1 GPU), empty                   -> {"node-2": {..., "team": None, "free": 1}}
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

    # Step 3. Place queued jobs, one at a time, in the order the policy chooses.
    # After each placement the in-memory counts are updated, so the policy's next choice sees it:
    #   queued: nlp job-1 (2 GPUs), vision job-2 (1 GPU), nlp job-4 (1 GPU); running: none
    #   pick -> job-1 (tie on 0 GPUs; nlp's oldest job is older) -> placed, running_gpus = {nlp: 2}
    #   pick -> job-2 (vision has 0 running, fewer than nlp's 2)   -> placed or waits
    #   pick -> job-4 ...
    # Blocking: once an overdue job cannot be placed, every later job is just added to `waiting`.
    def _place_jobs(self, now: int) -> tuple[list[dict], dict | None]:
        """Place queued jobs in policy order.

        Returns the jobs still waiting (in that order) and the overdue job that blocked the rest, if any.
        """
        queued = self.store.all("SELECT * FROM jobs WHERE state = 'queued'")
        nodes = self._free_gpus()
        running_gpus = {  # e.g. {"nlp": 6, "vision": 1}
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
            # Placed: update the in-memory view first (so later jobs in this tick see it), then the database.
            node["free"] -= job["gpus"]
            node["team"] = job["team"]
            running_gpus[job["team"]] = running_gpus.get(job["team"], 0) + job["gpus"]
            # e.g. placed at 10:06 with sim_actual_minutes=24 -> sim_end_at = 10:30.
            # No sim_actual_minutes (a real API job) -> runs until /complete or /cancel.
            sim_end = now + job["sim_actual_minutes"] * 60 if job["sim_actual_minutes"] is not None else None
            self.store.run(
                "UPDATE jobs SET state = 'running', started_at = ?, node_id = ?, sim_end_at = ? WHERE id = ?",
                now,
                node["id"],
                sim_end,
                job["id"],
            )
            self.store.run("UPDATE nodes SET team = ?, idle_since = NULL WHERE id = ?", job["team"], node["id"])
        return waiting, blocker

    # Best fit: among nodes this job may use, the one with the LEAST free space that still fits.
    # This keeps big gaps free for big jobs.
    #   job: vision, 1 GPU
    #   node-1: nlp,   3 free  -> not allowed (another team's node)
    #   node-2: None,  8 free  -> fits
    #   node-3: vision, 2 free -> fits, tighter  <- chosen
    @staticmethod
    def _best_fit(job: dict, nodes) -> dict | None:
        """The node with the least free space that fits, tagged to this team or untagged."""
        fits = [n for n in nodes if n["free"] >= job["gpus"] and n["team"] in (None, job["team"])]
        return min(fits, key=lambda n: (n["free"], n["id"]), default=None)

    # Step 4. Launch nodes for waiting jobs. Two passes:
    #
    # Pass 1, "covered": a node already launching for the same team will take the job when it is ready.
    #   node-5 (4 GPUs) launching for vision; waiting vision jobs of 1, 2 and 2 GPUs
    #   -> the 1 and the first 2 are covered (planned room 4 -> 3 -> 1); the last 2 is uncovered.
    #
    # Pass 2, launch for each uncovered job:
    #   - at the 10-node cap, first give back an idle node (if none is idle, stop: nothing can launch);
    #   - size: the team's uncovered GPUs, e.g. vision 1 + 1 + 2 = 4 -> a 4-GPU node for all three;
    #     but with 5+ nodes alive and a busy team (4+ GPUs running or waiting) -> an 8-GPU node;
    #   - the new node then covers as many of that team's later jobs as fit (set to None in the list).
    def _launch_nodes(self, waiting: list[dict], now: int):
        """Launch nodes for waiting jobs that no launching node will cover."""
        launching = self.store.all("SELECT * FROM nodes WHERE state = 'launching'")
        running_gpus = {
            r["team"]: r["gpus"]
            for r in self.store.all("SELECT team, SUM(gpus) AS gpus FROM jobs WHERE state = 'running' GROUP BY team")
        }
        planned = {n["id"]: n["gpus"] for n in launching}  # room left on launching nodes, virtually
        alive = len(launching) + self.store.one("SELECT COUNT(*) AS n FROM nodes WHERE state = 'ready'")["n"]
        uncovered = []
        for job in waiting:
            node = next(
                (n for n in launching if n["launched_for"] == job["team"] and planned[n["id"]] >= job["gpus"]), None
            )
            if node:
                planned[node["id"]] -= job["gpus"]
            else:
                uncovered.append(job)

        for i, job in enumerate(uncovered):
            if job is None:  # already covered by a node launched earlier in this loop
                continue
            if alive >= MAX_NODES:
                if not self._reclaim_idle_node(now):
                    return
                alive -= 1
            # Size the node to this team's uncovered demand, so a burst of small jobs shares one node.
            # Node slots are capped: once half are used, a busy team (4+ GPUs running or waiting)
            # gets the largest type, so a burst does not fill the cap with 1-GPU nodes.
            #   demand 1, quiet cluster              -> want 1 (gpu-s)
            #   demand 3, quiet cluster              -> want 3 (gpu-m is the smallest with >= 3)
            #   demand 12                            -> want 8 (capped: the largest node has 8)
            #   6 nodes alive, team runs 4 + needs 1 -> want 8 (gpu-l)
            demand = sum(j["gpus"] for j in uncovered[i:] if j and j["team"] == job["team"])
            busy_team = demand + running_gpus.get(job["team"], 0) >= 4
            want = 8 if alive >= MAX_NODES // 2 and busy_team else max(job["gpus"], min(demand, 8))
            node_id, node_gpus = self._try_launch(want, job["gpus"], now)
            if node_id is None:  # every suitable type unavailable or backing off; try again next tick
                continue
            alive += 1
            free = node_gpus
            for k in range(i, len(uncovered)):  # mark the team's jobs this node will cover
                j = uncovered[k]
                if j and j["team"] == job["team"] and j["gpus"] <= free:
                    free -= j["gpus"]
                    uncovered[k] = None
            self.store.run(
                "INSERT INTO nodes (id, type, gpus, state, launched_for, launched_at) VALUES (?, ?, ?, 'launching', ?, ?)",
                node_id,
                self._type_name(node_gpus),
                node_gpus,
                job["team"],
                now,
            )

    # Which node types to try, in order:
    #   want 4, job needs 2 -> gpu-m (4), gpu-l (8), then smaller ones that still fit: none (gpu-s has 1)
    #   want 8, job needs 1 -> gpu-l (8), then smaller: gpu-m (4), gpu-s (1)
    # A type that failed with CapacityUnavailable in the last 5 minutes is skipped (backoff).
    #   10:12 gpu-l fails -> backoff until 10:17 -> gpu-m is tried right away;
    #   10:13 gpu-l is not even asked for; 10:17 it is tried again.
    def _try_launch(self, want_gpus: int, min_gpus: int, now: int) -> tuple[str | None, int]:
        """Try the smallest type with >= want_gpus, then larger ones, then smaller ones that still fit."""
        sizes = sorted(NODE_TYPES.items(), key=lambda kv: kv[1][0])  # [("gpu-s", (1, 1.0)), ("gpu-m", ...), ...]
        order = [t for t in sizes if t[1][0] >= want_gpus] + [
            t for t in reversed(sizes) if min_gpus <= t[1][0] < want_gpus
        ]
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

    # 4 -> "gpu-m"
    @staticmethod
    def _type_name(gpus: int) -> str:
        return next(name for name, (g, _) in NODE_TYPES.items() if g == gpus)

    # At the cap with jobs waiting, an empty node is useless (placement already ran and nobody fit it).
    #   10 nodes alive, node-4 idle since 10:20, node-7 idle since 10:35 -> terminate node-4.
    def _reclaim_idle_node(self, now: int) -> bool:
        """At the node cap, give back the longest-idle empty node to make room for a launch."""
        node = self.store.one(
            "SELECT * FROM nodes WHERE state = 'ready' AND idle_since IS NOT NULL ORDER BY idle_since, id LIMIT 1"
        )
        if node is None:
            return False
        self._terminate(node["id"], now)
        return True

    # Step 5. "More than N minutes", N = 10:
    #   idle since 10:30 -> kept at 10:40 (exactly 10 min), terminated at 10:41.
    def _reap(self, now: int):
        for node in self.store.all(
            "SELECT * FROM nodes WHERE state = 'ready' AND idle_since IS NOT NULL AND ? - idle_since > ?",
            now,
            self.idle_seconds,
        ):
            self._terminate(node["id"], now)

    # Tell the provider (billing stops) and record it on our side.
    def _terminate(self, node_id: str, now: int):
        self.provider.terminate_node(node_id, now)
        self.store.run("UPDATE nodes SET state = 'terminated', ended_at = ? WHERE id = ?", now, node_id)

    # ------------------------------------------------------------------ read views
    # list_jobs("queued", "nlp") -> SELECT * FROM jobs WHERE 1 = 1 AND state = ? AND team = ? ORDER BY seq LIMIT ?
    # ("WHERE 1 = 1" lets every filter start with AND.)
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

    # Same loop as _place_jobs, without placing anything: ask the policy again and again.
    # (running_gpus is not updated here, so this is the order "as of now", not a prediction.)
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

    # Each node with a "free_gpus" field: a number for ready nodes, None for launching or ended ones.
    def _nodes(self, include_ended: bool) -> list[dict]:
        nodes = self.store.all("SELECT * FROM nodes ORDER BY launched_at, id")
        if not include_ended:
            nodes = [n for n in nodes if n["state"] in ALIVE]
        free = self._free_gpus()
        for n in nodes:
            n["free_gpus"] = free[n["id"]]["free"] if n["id"] in free else None
        return nodes
