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
"""

from collections import defaultdict

from constants import MIN_BILLING_SECONDS, NODE_TYPES


def overlap(a: int, b: int, lo: int, hi: int) -> int:
    """Seconds of [a, b) inside [lo, hi)."""
    return max(0, min(b, hi) - max(a, lo))


def cost_report(store, now: int, start: int | None = None, end: int | None = None) -> dict:
    if start is None:   # default: from the first node launch
        first = store.one("SELECT MIN(launched_at) AS t FROM nodes")["t"]
        start = first if first is not None else now
    end = now if end is None else min(end, now)
    teams = defaultdict(lambda: {"gpu_hours": 0.0, "direct_cost": 0.0, "idle_cost": 0.0})
    overhead = {"idle_cost": 0.0, "failed_launch_cost": 0.0, "min_billing_cost": 0.0}

    for node in store.all("SELECT * FROM nodes"):
        node_price = NODE_TYPES[node["type"]][1] / 3600          # $ per node-second
        gpu_price = node_price / node["gpus"]                     # $ per GPU-second
        node_end = node["ended_at"] if node["ended_at"] is not None else now

        # Startup: from launch until ready (or until the provider reported the launch failed).
        boot_end = node["ready_at"] if node["ready_at"] is not None else node_end
        boot = overlap(node["launched_at"], boot_end, start, end) * node_price
        if node["state"] == "failed":
            overhead["failed_launch_cost"] += boot
        else:
            teams[node["launched_for"]]["idle_cost"] += boot

        # Minimum billing top-up, counted at the moment the node ended.
        if node["ended_at"] is not None and start <= node["ended_at"] < end:
            short = MIN_BILLING_SECONDS - (node["ended_at"] - node["launched_at"])
            if short > 0:
                overhead["min_billing_cost"] += short * node_price

        if node["ready_at"] is None:
            continue

        # Ready time: cut it into slices where the set of running jobs does not change.
        jobs = store.all(
            "SELECT team, gpus, started_at, COALESCE(ended_at, ?) AS ended_at FROM jobs "
            "WHERE node_id = ? AND started_at IS NOT NULL", now, node["id"],
        )
        cuts = sorted({node["ready_at"], node_end} | {t for j in jobs for t in (j["started_at"], j["ended_at"])})
        for a, b in zip(cuts, cuts[1:]):
            seconds = overlap(a, b, start, end)
            if seconds == 0:
                continue
            running = [j for j in jobs if j["started_at"] < b and j["ended_at"] > a]
            for j in running:
                teams[j["team"]]["direct_cost"] += j["gpus"] * gpu_price * seconds
                teams[j["team"]]["gpu_hours"] += j["gpus"] * seconds / 3600
            free = node["gpus"] - sum(j["gpus"] for j in running)
            if running:   # all running jobs share one team (security rule)
                teams[running[0]["team"]]["idle_cost"] += free * gpu_price * seconds
            else:
                overhead["idle_cost"] += free * gpu_price * seconds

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
