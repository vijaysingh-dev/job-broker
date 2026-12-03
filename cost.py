"""Cost report: GPU-hours and cost per team for a time window.

Every second of every node is billed by the provider. We split each node-second per GPU
(price per GPU-second = node price / node GPUs) and give each piece an owner:

  team direct_cost   GPUs running that team's jobs.
  team idle_cost     - free GPUs on a node while it runs that team's jobs: the security rule
                       (one team per node) is what stops anyone else using them;
                     - the startup time of a node launched for that team (4-8 min, billed).
  platform_overhead  - idle_cost: empty nodes waiting for the reaper. The reaper timeout is a
                       platform setting, so the platform team owns this number;
                     - failed_launch_cost: launches that never became ready (provider's fault);
                     - min_billing_cost: top-up to the 10-minute minimum for short-lived nodes.

Team costs + platform overhead = the provider's bill (a test checks this).
Costs are counted when they happen; a minimum-billing top-up is counted when the node ends.

Worked example: one gpu-m node ($4.50/h, 4 GPUs -> $1.125 per GPU-hour), launched for nlp.
  10:00-10:06  starting up                      6 min x $4.50/h            = $0.45  -> nlp idle
  10:06-10:36  job-1 (nlp, 2 GPUs) runs        2 GPUs x 0.5 h x $1.125     = $1.125 -> nlp direct
               the other 2 GPUs are free       2 GPUs x 0.5 h x $1.125     = $1.125 -> nlp idle
  10:36-10:47  empty, waiting for the reaper   11 min x $4.50/h            = $0.825 -> platform overhead
  Total $3.525 = what the provider bills for 47 minutes of a gpu-m.
"""

from collections import defaultdict

from constants import MIN_BILLING_SECONDS, NODE_TYPES


# How much of [a, b) falls inside the report window [lo, hi).
#   node ran 10:00-12:00, window 11:00-13:00 -> 1 h
#   node ran 10:00-12:00, window 13:00-14:00 -> 0
def overlap(a: int, b: int, lo: int, hi: int) -> int:
    """Seconds of [a, b) inside [lo, hi)."""
    return max(0, min(b, hi) - max(a, lo))


def cost_report(store, now: int, start: int | None = None, end: int | None = None) -> dict:
    if start is None:  # default: from the first node launch
        first = store.one("SELECT MIN(launched_at) AS t FROM nodes")["t"]
        start = first if first is not None else now
    end = now if end is None else min(end, now)  # the future has not been billed yet
    teams = defaultdict(lambda: {"gpu_hours": 0.0, "direct_cost": 0.0, "idle_cost": 0.0})
    overhead = {"idle_cost": 0.0, "failed_launch_cost": 0.0, "min_billing_cost": 0.0}

    for node in store.all("SELECT * FROM nodes"):
        node_price = NODE_TYPES[node["type"]][1] / 3600  # $ per node-second
        gpu_price = node_price / node["gpus"]  # $ per GPU-second
        node_end = node["ended_at"] if node["ended_at"] is not None else now  # still alive: count until now

        # Startup: from launch until ready (or until the provider reported the launch failed).
        #   launched 10:00, ready 10:06            -> 6 min, charged to launched_for team
        #   launched 10:00, never ready, failed 10:15 -> 15 min, platform overhead (failed launch)
        boot_end = node["ready_at"] if node["ready_at"] is not None else node_end
        boot = overlap(node["launched_at"], boot_end, start, end) * node_price
        if node["state"] == "failed":
            overhead["failed_launch_cost"] += boot
        else:
            teams[node["launched_for"]]["idle_cost"] += boot

        # Minimum billing top-up, counted at the moment the node ended.
        #   launched 10:00, terminated 10:07 -> billed 10 min, used 7 -> 3 min top-up -> overhead
        if node["ended_at"] is not None and start <= node["ended_at"] < end:
            short = MIN_BILLING_SECONDS - (node["ended_at"] - node["launched_at"])
            if short > 0:
                overhead["min_billing_cost"] += short * node_price

        if node["ready_at"] is None:  # never became ready: nothing ran on it
            continue

        # Ready time: cut it into slices where the set of running jobs does not change.
        #   node ready 10:06, ended 10:47; job-1 10:06-10:36, job-3 10:20-10:30
        #   cuts = [10:06, 10:20, 10:30, 10:36, 10:47]
        #   10:06-10:20 job-1          10:20-10:30 job-1 + job-3
        #   10:30-10:36 job-1          10:36-10:47 nothing (empty)
        # Within a slice: each job pays for its GPUs; the free GPUs go to the team on the node,
        # or to platform overhead if the node is empty.
        jobs = store.all(
            "SELECT team, gpus, started_at, COALESCE(ended_at, ?) AS ended_at FROM jobs "  # running: until now
            "WHERE node_id = ? AND started_at IS NOT NULL",
            now,
            node["id"],
        )
        cuts = sorted({node["ready_at"], node_end} | {t for j in jobs for t in (j["started_at"], j["ended_at"])})
        for a, b in zip(cuts, cuts[1:]):  # consecutive pairs: (10:06, 10:20), (10:20, 10:30), ...
            seconds = overlap(a, b, start, end)
            if seconds == 0:
                continue
            running = [j for j in jobs if j["started_at"] < b and j["ended_at"] > a]
            for j in running:
                teams[j["team"]]["direct_cost"] += j["gpus"] * gpu_price * seconds
                teams[j["team"]]["gpu_hours"] += j["gpus"] * seconds / 3600
            free = node["gpus"] - sum(j["gpus"] for j in running)
            if running:  # all running jobs share one team (security rule)
                teams[running[0]["team"]]["idle_cost"] += free * gpu_price * seconds
            else:
                overhead["idle_cost"] += free * gpu_price * seconds

    # Round only at the end, so rounding errors do not add up across thousands of slices.
    report_teams = {}
    for team, t in sorted(teams.items()):
        total = t["direct_cost"] + t["idle_cost"]
        report_teams[team] = {
            "gpu_hours": round(t["gpu_hours"], 2),
            "direct_cost": round(t["direct_cost"], 2),
            "idle_cost": round(t["idle_cost"], 2),
            "total_cost": round(total, 2),
        }
    overhead_total = sum(overhead.values())
    team_total = sum(t["direct_cost"] + t["idle_cost"] for t in teams.values())
    return {
        "from": start,
        "to": end,
        "teams": report_teams,
        "platform_overhead": {**{k: round(v, 2) for k, v in overhead.items()}, "total_cost": round(overhead_total, 2)},
        "total_cost": round(team_total + overhead_total, 2),
    }
