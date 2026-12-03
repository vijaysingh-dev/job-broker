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

Jobs are plain dicts (rows from the jobs table); the fields used here are
seq, team, priority and submitted_at.
"""

from abc import ABC, abstractmethod

from constants import AGING_PER_HOUR, OVERDUE_SECONDS, PRIORITY_RANK


# Lower = served first. high = 1, normal = 2, low = 3, and each hour of waiting takes off 1, down to 1.
#   low job, waited 0 min   -> 3.0
#   low job, waited 30 min  -> 2.5   (still behind a fresh normal job, which is 2.0)
#   low job, waited 1 h     -> 2.0   (same as a fresh normal job; first-come breaks the tie)
#   low job, waited 2 h+    -> 1.0   (same as high, never better)
#   high job, any wait      -> 1.0
def effective_priority(job: dict, now: int) -> float:
    waited_hours = (now - job["submitted_at"]) / 3600
    return max(PRIORITY_RANK["high"], PRIORITY_RANK[job["priority"]] - AGING_PER_HOUR * waited_hours)


# Submitted 10:00, OVERDUE_SECONDS = 2 h -> overdue from 12:00.
def is_overdue(job: dict, now: int) -> bool:
    return now - job["submitted_at"] >= OVERDUE_SECONDS


# A policy only answers two questions; the engine does the placing.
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

    # Example at 14:00, running_gpus = {"vision": 8, "nlp": 2}:
    #   queued: job-3  vision low    submitted 11:30  (waited 2.5 h -> overdue)
    #           job-7  nlp    normal submitted 13:50
    #           job-8  speech low    submitted 13:00
    #           job-9  speech high   submitted 13:55
    #   Rule 1: job-3 is overdue -> pick job-3, whatever its team or priority.
    #   Without job-3:
    #     Rule 2: teams by GPUs running: speech 0, nlp 2 -> speech.
    #     Rule 3: inside speech, job-8 is low but waited 1 h -> 2.0; job-9 is high -> 1.0 -> pick job-9.
    def pick(self, queued, running_gpus, now):
        overdue = [j for j in queued if is_overdue(j, now)]
        if overdue:
            return min(overdue, key=lambda j: j["seq"])  # lowest seq = submitted first

        # For each team, the seq of its oldest waiting job: {"nlp": 7, "speech": 8}
        oldest = {}
        for j in queued:
            oldest[j["team"]] = min(oldest.get(j["team"], j["seq"]), j["seq"])
        # Fewest GPUs running; on a tie, the team that has waited longest.
        #   {"speech": 0, "forecast": 0}, speech oldest seq 8, forecast oldest seq 5 -> forecast
        team = min(oldest, key=lambda t: (running_gpus.get(t, 0), oldest[t]))

        # Inside the team: best effective priority, then first come.
        return min(
            (j for j in queued if j["team"] == team),
            key=lambda j: (effective_priority(j, now), j["seq"]),
        )

    # The overdue job holds the queue: e.g. an 8-GPU job that has waited 2 h is not overtaken
    # by 1-GPU jobs that keep filling every gap.
    def blocks_others(self, job, now):
        return is_overdue(job, now)


class PriorityFifo(SchedulingStrategy):
    name = "priority-fifo"

    # All teams in one line: all high jobs first (oldest first), then normal, then low.
    #   queued: job-2 low, job-5 high, job-6 normal, job-7 high -> job-5, job-7, job-6, job-2
    # A low job can wait forever while high and normal jobs keep coming.
    def pick(self, queued, running_gpus, now):
        return min(queued, key=lambda j: (PRIORITY_RANK[j["priority"]], j["seq"]))


# Name -> class, used by the API (BROKER_POLICY) and the replay (--policies).
#   {"fair": FairShare, "priority-fifo": PriorityFifo}
POLICIES = {p.name: p for p in (FairShare, PriorityFifo)}
