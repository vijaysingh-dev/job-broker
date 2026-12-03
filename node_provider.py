"""Fake cloud provider.

- launch_node(type) -> node id. Raises CapacityUnavailable (in bursts) or NodeLimitReached.
- A node is ready 4-8 minutes after launch; 3% never become ready and are reported failed at 15 minutes.
- Billing starts at launch (see cost.py).

Its state is in the same SQLite file, so after a restart its nodes are still alive and billing.
Randomness is restart-safe: draw number n always gives the same value for a given seed, and n is saved.

The broker only talks to it through: launch_node, terminate_node, status and bill.
"""

import random

from constants import (
    LAUNCH_FAILURE_RATE,
    LAUNCH_FAILURE_SECONDS,
    MAX_NODES,
    MIN_BILLING_SECONDS,
    NODE_START_SECONDS,
    NODE_TYPES,
    OUTAGE_SECONDS,
    OUTAGE_START_RATE,
)
from store import Store


class CapacityUnavailable(Exception):
    """The provider has no nodes of this type right now. Try another type, or later."""


class NodeLimitReached(Exception):
    """10 nodes are already alive. Terminate one first."""


class NodeProvider:
    def __init__(
        self,
        store: Store,
        seed: int = 1,
        launch_failure_rate: float = LAUNCH_FAILURE_RATE,
        outage_start_rate: float = OUTAGE_START_RATE,
    ):
        self.store = store
        self.seed = seed  # same seed = same launches, outages and start times (replays are repeatable)
        self.launch_failure_rate = launch_failure_rate  # tests set these to 0 or 1
        self.outage_start_rate = outage_start_rate

    # A fresh random generator for each launch, built from (seed, draw number).
    #   seed=1, draws so far=4  ->  Random("1:5"), and the saved count becomes 5.
    # Random("1:5") gives the same numbers every time, so after a restart the provider
    # continues with Random("1:6"), exactly as an uninterrupted run would.
    # (One shared Random object would lose its position when the process stops.)
    def _random(self) -> random.Random:
        n = int(self.store.get_meta("provider_draws", 0)) + 1  # type: ignore
        self.store.set_meta("provider_draws", n)
        return random.Random(f"{self.seed}:{n}")

    # Nodes that count against the 10-node limit: not terminated, and not a failed launch.
    #   e.g. a never-ready node launched at 10:00 still counts at 10:14,
    #        but from 10:15 the provider has reported it failed, so it no longer counts.
    def _alive_count(self, now: int) -> int:
        row = self.store.one(
            "SELECT COUNT(*) AS n FROM provider_nodes WHERE terminated_at IS NULL "
            "AND NOT (never_ready = 1 AND launched_at + ? <= ?)",
            LAUNCH_FAILURE_SECONDS,
            now,
        )
        return row["n"]

    def launch_node(self, node_type: str, now: int) -> str:
        if node_type not in NODE_TYPES:
            raise ValueError(f"unknown node type {node_type}")
        if self._alive_count(now) >= MAX_NODES:
            raise NodeLimitReached()

        # 1. Already in an outage for this type? Fail straight away.
        #    e.g. gpu-l outage until 10:40: every gpu-l launch from 10:12 to 10:39 fails,
        #    while gpu-m launches may still work. That makes failures come in bursts.
        outage = self.store.one("SELECT until FROM provider_outages WHERE type = ?", node_type)
        if outage and outage["until"] > now:
            raise CapacityUnavailable(node_type)

        # 2. Each launch has a 5% chance to start a new outage of 10-60 minutes for this type.
        #    e.g. at 10:12 the draw is 0.03 (< 0.05), the outage length drawn is 28 min:
        #    this launch fails, and gpu-l stays unavailable until 10:40.
        rng = self._random()
        if rng.random() < self.outage_start_rate:
            until = now + rng.randint(*OUTAGE_SECONDS)
            self.store.run("INSERT OR REPLACE INTO provider_outages VALUES (?, ?)", node_type, until)
            raise CapacityUnavailable(node_type)

        # 3. Success. Decide now when it will be ready (4-8 min), and whether it is one
        #    of the ~3% that never become ready.
        #    e.g. launched 10:00, draw 372 s -> ready at 10:06:12.
        #    If never_ready: it stays "launching" and is reported failed at 10:15.
        node_id = self.store.next_id("provider_node_counter", "node")
        ready_at = now + rng.randint(*NODE_START_SECONDS)
        never_ready = rng.random() < self.launch_failure_rate
        self.store.run(
            "INSERT INTO provider_nodes VALUES (?, ?, ?, ?, ?, NULL)",
            node_id,
            node_type,
            now,
            ready_at,
            int(never_ready),
        )
        return node_id

    # Stop billing for the node. Terminating twice is harmless: the second call changes nothing,
    # because of "terminated_at IS NULL".
    def terminate_node(self, node_id: str, now: int):
        self.store.run(
            "UPDATE provider_nodes SET terminated_at = ? WHERE id = ? AND terminated_at IS NULL",
            now,
            node_id,
        )

    # What the broker sees when it asks about a node, and since when.
    # Example: a node launched at 10:00 with ready_at 10:06:12
    #   status at 10:03 -> ("launching", None)
    #   status at 10:07 -> ("ready", 10:06:12)       the time it really became ready
    # A never-ready node launched at 10:00:
    #   status at 10:14 -> ("launching", None)
    #   status at 10:15 -> ("failed", 10:15)
    def status(self, node_id: str, now: int) -> tuple[str, int | None]:
        """Returns (state, time it entered that state): launching, ready, failed or terminated."""
        n = self.store.one("SELECT * FROM provider_nodes WHERE id = ?", node_id)
        if n["terminated_at"] is not None:
            return "terminated", n["terminated_at"]
        if n["never_ready"]:
            failed_at = n["launched_at"] + LAUNCH_FAILURE_SECONDS
            return ("failed", failed_at) if now >= failed_at else ("launching", None)
        return ("ready", n["ready_at"]) if now >= n["ready_at"] else ("launching", None)

    # The provider's bill: every node, per second from launch until it ended (or until now).
    # Nodes that have ended pay at least 10 minutes.
    # Examples, gpu-m at $4.50/h:
    #   ran 60 min, terminated          -> 3600 s       -> $4.50
    #   ran 3 min, terminated           -> 600 s (min)  -> $0.75
    #   never ready, failed at 15 min   -> 900 s        -> $1.125   (billed from launch, as the brief says)
    #   still running, 5 min so far     -> 300 s        -> $0.375   (minimum only applies once it ends)
    def bill(self, now: int) -> float:
        """Total charged so far: per second from launch, 10-minute minimum once a node has ended."""
        total = 0.0
        for n in self.store.all("SELECT * FROM provider_nodes"):
            end = n["terminated_at"]
            if end is None and n["never_ready"] and now >= n["launched_at"] + LAUNCH_FAILURE_SECONDS:
                end = n["launched_at"] + LAUNCH_FAILURE_SECONDS  # a failed launch ends when it is reported
            seconds = (end if end is not None else now) - n["launched_at"]
            if end is not None:
                seconds = max(seconds, MIN_BILLING_SECONDS)
            total += seconds / 3600 * NODE_TYPES[n["type"]][1]  # NODE_TYPES[type] = (gpus, price per hour)
        return total
