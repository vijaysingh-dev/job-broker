"""Shared types, prices and tunable settings."""

from datetime import UTC, datetime
from enum import Enum


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


FINISHED_STATES = {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED}

# Lower number = served first (same convention as a PriorityQueue).
PRIORITY_RANK = {"high": 1, "normal": 2, "low": 3}

VALID_GPUS = (1, 2, 4, 8)

# Node types from the brief: name -> (gpus, price per hour in USD).
NODE_TYPES = {
    "gpu-s": (1, 1.00),
    "gpu-m": (4, 4.50),
    "gpu-l": (8, 8.50),
}

# --- simulation and provider -------------------------------------------------
TICK_SECONDS = 60  # the engine runs once per simulated minute
MAX_NODES = 10  # provider limit on nodes alive at once
NODE_START_SECONDS = (4 * 60, 8 * 60)  # a node becomes ready 4-8 minutes after launch
LAUNCH_FAILURE_RATE = 0.03  # launches that never become ready
LAUNCH_FAILURE_SECONDS = 15 * 60  # ...the provider reports them failed after 15 minutes
MIN_BILLING_SECONDS = 10 * 60  # 10-minute minimum per node
OUTAGE_START_RATE = 0.05  # chance a launch starts a capacity outage for that type
OUTAGE_SECONDS = (10 * 60, 60 * 60)  # an outage lasts 10-60 minutes (failures come in bursts)

# --- scheduling --------------------------------------------------------------
DEFAULT_IDLE_MINUTES = 10  # reaper: terminate a node idle for more than this
AGING_PER_HOUR = 1.0  # a waiting job gains 1 priority level per hour
OVERDUE_SECONDS = 2 * 3600  # a job waiting this long goes first and blocks others
BACKOFF_SECONDS = 5 * 60  # after CapacityUnavailable, skip that node type for 5 minutes

DEFAULT_START = "2025-03-03T00:00:00Z"


def to_ts(iso: str) -> int:
    """ISO 8601 (UTC) -> unix seconds."""
    return int(datetime.fromisoformat(iso).timestamp())


def to_iso(ts: int | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
