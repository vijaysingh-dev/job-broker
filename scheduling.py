"""Which queued job goes next.

FairShare (recommended):
  1. A job waiting more than OVERDUE_SECONDS goes first (oldest first), and if it cannot be
     placed nothing else is placed in that pass. This bounds every job's wait.
  2. Otherwise pick the team with the fewest GPUs running right now (tie: the team whose oldest
     job has waited longest).
  3. Inside the team: effective priority, then FIFO. Effective priority improves by
     AGING_PER_HOUR per hour waited and stops at "high", so low jobs cannot starve.

PriorityFifo (alternative for the comparison): priority, then FIFO, across all teams.
No team step, no aging, no overdue rule.
"""

from abc import ABC, abstractmethod

from constants import AGING_PER_HOUR, OVERDUE_SECONDS, PRIORITY_RANK


def effective_priority(job: dict, now: int) -> float:
    waited_hours = (now - job["submitted_at"]) / 3600
    return max(PRIORITY_RANK["high"], PRIORITY_RANK[job["priority"]] - AGING_PER_HOUR * waited_hours)


def is_overdue(job: dict, now: int) -> bool:
    return now - job["submitted_at"] >= OVERDUE_SECONDS


class SchedulingStrategy(ABC):
    name: str

    @abstractmethod
    def pick(self, queued: list[dict], running_gpus: dict[str, int], now: int) -> dict:
        """Return the job from `queued` (non-empty) to try to place next."""

    def blocks_others(self, job: dict, now: int) -> bool:
        """If this job cannot be placed, should the rest of the queue wait?"""
        return False


class FairShare(SchedulingStrategy):
    name = "fair"

    def pick(self, queued, running_gpus, now):
        overdue = [j for j in queued if is_overdue(j, now)]
        if overdue:
            return min(overdue, key=lambda j: j["seq"])

        oldest = {}
        for j in queued:
            oldest[j["team"]] = min(oldest.get(j["team"], j["seq"]), j["seq"])
        team = min(oldest, key=lambda t: (running_gpus.get(t, 0), oldest[t]))

        return min(
            (j for j in queued if j["team"] == team),
            key=lambda j: (effective_priority(j, now), j["seq"]),
        )

    def blocks_others(self, job, now):
        return is_overdue(job, now)


class PriorityFifo(SchedulingStrategy):
    name = "priority-fifo"

    def pick(self, queued, running_gpus, now):
        return min(queued, key=lambda j: (PRIORITY_RANK[j["priority"]], j["seq"]))


POLICIES = {p.name: p for p in (FairShare, PriorityFifo)}
