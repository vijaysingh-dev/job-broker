"""Fake cloud provider.

- launch_node(type) -> node id. Raises CapacityUnavailable (in bursts) or NodeLimitReached.
- A node is ready 4-8 minutes after launch; 3% never become ready and are reported failed at 15 minutes.
- Billing starts at launch (see cost.py).

Its state is in the same SQLite file, so after a restart its nodes are still alive and billing.
Randomness is restart-safe: draw number n always gives the same value for a given seed, and n is saved.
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
    pass


class NodeLimitReached(Exception):
    pass


class NodeProvider:
    def __init__(
        self,
        store: Store,
        seed: int = 1,
        launch_failure_rate: float = LAUNCH_FAILURE_RATE,
        outage_start_rate: float = OUTAGE_START_RATE,
    ):
        self.store = store
        self.seed = seed
        self.launch_failure_rate = launch_failure_rate  # tests set these to 0 or 1
        self.outage_start_rate = outage_start_rate

    def _random(self) -> random.Random:
        n = int(self.store.get_meta("provider_draws", 0)) + 1  # type: ignore
        self.store.set_meta("provider_draws", n)
        return random.Random(f"{self.seed}:{n}")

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

        outage = self.store.one("SELECT until FROM provider_outages WHERE type = ?", node_type)
        if outage and outage["until"] > now:
            raise CapacityUnavailable(node_type)

        rng = self._random()
        if rng.random() < self.outage_start_rate:
            until = now + rng.randint(*OUTAGE_SECONDS)
            self.store.run("INSERT OR REPLACE INTO provider_outages VALUES (?, ?)", node_type, until)
            raise CapacityUnavailable(node_type)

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

    def terminate_node(self, node_id: str, now: int):
        self.store.run(
            "UPDATE provider_nodes SET terminated_at = ? WHERE id = ? AND terminated_at IS NULL",
            now,
            node_id,
        )

    def status(self, node_id: str, now: int) -> tuple[str, int | None]:
        """Returns (state, time it entered that state): launching, ready, failed or terminated."""
        n = self.store.one("SELECT * FROM provider_nodes WHERE id = ?", node_id)
        if n["terminated_at"] is not None:
            return "terminated", n["terminated_at"]
        if n["never_ready"]:
            failed_at = n["launched_at"] + LAUNCH_FAILURE_SECONDS
            return ("failed", failed_at) if now >= failed_at else ("launching", None)
        return ("ready", n["ready_at"]) if now >= n["ready_at"] else ("launching", None)

    def bill(self, now: int) -> float:
        """Total charged so far: per second from launch, 10-minute minimum once a node has ended."""
        total = 0.0
        for n in self.store.all("SELECT * FROM provider_nodes"):
            end = n["terminated_at"]
            if end is None and n["never_ready"] and now >= n["launched_at"] + LAUNCH_FAILURE_SECONDS:
                end = n["launched_at"] + LAUNCH_FAILURE_SECONDS
            seconds = (end if end is not None else now) - n["launched_at"]
            if end is not None:
                seconds = max(seconds, MIN_BILLING_SECONDS)
            total += seconds / 3600 * NODE_TYPES[n["type"]][1]
        return total
