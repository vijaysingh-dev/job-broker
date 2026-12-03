"""Replay a trace through the broker and report wait times and total cost.

    python simulator.py data/01a_trace.csv                 # both policies, seed 1
    python simulator.py data/01a_trace.csv --seeds 1 2 3 --idle-minutes 10

Trace handling (the data is deliberately imperfect):
  - rows are sorted by submitted_at (28 are out of order in 01a_trace.csv);
  - rows with an invalid request (gpus not 1/2/4/8, unknown priority, non-positive minutes) are
    rejected, as the API would reject them, and listed;
  - exact duplicate rows are treated as client retries: the idempotency key is a hash of the row,
    so the broker's own idempotency check drops them.
"""

import argparse
import csv
import hashlib
import math
import statistics

from constants import PRIORITY_RANK, VALID_GPUS, to_iso, to_ts
from engine import Engine
from node_provider import NodeProvider
from scheduling import POLICIES
from store import Store


def load_trace(path: str) -> tuple[list[dict], list[tuple[dict, str]]]:
    rows, rejected = [], []
    with open(path, newline="") as f:
        for raw in csv.DictReader(f):
            try:
                row = {
                    "key": hashlib.sha256(",".join(raw.values()).encode()).hexdigest()[:16],
                    "at": to_ts(raw["submitted_at"]),
                    "team": raw["team"].strip(),
                    "gpus": int(raw["gpus"]),
                    "estimated_minutes": int(raw["estimated_minutes"]),
                    "actual_minutes": int(raw["actual_minutes"]),
                    "priority": raw["priority"].strip(),
                    "outcome": raw["outcome"].strip(),
                }
            except (KeyError, ValueError) as e:
                rejected.append((raw, f"unreadable: {e}"))
                continue
            problem = (
                f"gpus={row['gpus']} (must be one of {VALID_GPUS})"
                if row["gpus"] not in VALID_GPUS
                else f"priority={row['priority']}"
                if row["priority"] not in PRIORITY_RANK
                else "non-positive minutes"
                if min(row["estimated_minutes"], row["actual_minutes"]) <= 0
                else f"outcome={row['outcome']}"
                if row["outcome"] not in ("succeeded", "failed", "cancelled")
                else None
            )
            if problem:
                rejected.append((raw, problem))
            else:
                rows.append(row)
    rows.sort(key=lambda r: r["at"])  # stable: equal times keep file order
    return rows, rejected


def new_engine(db: str, policy: str, seed: int, idle_minutes: int, start: int) -> Engine:
    store = Store(db)
    return Engine(
        store,
        NodeProvider(store, seed),
        POLICIES[policy](),
        idle_minutes=idle_minutes,
        start=to_iso(start - start % 60),
    )


def submit_rows(engine: Engine, rows: list[dict]) -> int:
    """Submit each row at its time. Returns how many were dropped as duplicates."""
    duplicates = 0
    for row in rows:
        engine.advance_to(row["at"])
        _, created = engine.submit(
            {
                "team": row["team"],
                "gpus": row["gpus"],
                "estimated_minutes": row["estimated_minutes"],
                "priority": row["priority"],
                "sim_actual_minutes": row["actual_minutes"],
                "sim_outcome": row["outcome"],
            },
            idempotency_key=row["key"],
        )
        duplicates += not created
    return duplicates


def run_to_end(engine: Engine):
    """Advance until every job has finished and the reaper has returned every node."""
    while engine.list_jobs("queued", limit=1) or engine.list_jobs("running", limit=1) or engine.nodes():
        engine.advance_to(engine.now + 3600)


def summarize(engine: Engine) -> dict:
    store = engine.store
    waits = {}  # group (team, ALL, prio:x) -> wait minutes of each job
    for j in store.all("SELECT * FROM jobs ORDER BY seq"):
        wait = (j["started_at"] - j["submitted_at"]) / 60
        for group in (j["team"], "ALL", f"prio:{j['priority']}"):
            waits.setdefault(group, []).append(wait)
    return {
        "jobs": len(waits.get("ALL", [])),
        "total_cost": round(engine.provider.bill(engine.now), 2),
        "cost": engine.cost(),
        "nodes_launched": store.one("SELECT COUNT(*) AS n FROM nodes")["n"],
        "failed_launches": store.one("SELECT COUNT(*) AS n FROM nodes WHERE state = 'failed'")["n"],
        "waits": waits,
    }


def replay(rows: list[dict], policy: str, seed: int = 1, idle_minutes: int = 10, db: str = ":memory:") -> dict:
    engine = new_engine(db, policy, seed, idle_minutes, rows[0]["at"])
    duplicates = submit_rows(engine, rows)
    run_to_end(engine)
    result = {"policy": policy, "seed": seed, "duplicates_dropped": duplicates, **summarize(engine)}
    engine.store.close()
    return result


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def wait_table(results: list[dict]) -> list[str]:
    """Waits pooled over seeds, one row per team / priority."""
    groups = sorted({g for r in results for g in r["waits"]}, key=lambda g: (g.startswith("prio:"), g == "ALL", g))
    lines = [f"{'group':<16}{'jobs':>6}{'p50':>8}{'p90':>8}{'p95':>8}{'max':>8}{'<=10min':>9}"]
    for g in groups:
        w = [x for r in results for x in r["waits"].get(g, [])]
        within = sum(x <= 10 for x in w) / len(w)
        lines.append(
            f"{g:<16}{len(w) // len(results):>6}{percentile(w, 50):>8.1f}{percentile(w, 90):>8.1f}"
            f"{percentile(w, 95):>8.1f}{max(w):>8.1f}{within:>9.0%}"
        )
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--policies", nargs="+", default=list(POLICIES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[1])
    ap.add_argument("--idle-minutes", type=int, default=10)
    args = ap.parse_args()

    rows, rejected = load_trace(args.trace)
    print(f"{len(rows)} valid rows, {len(rejected)} rejected:")
    for raw, why in rejected:
        print(f"  rejected {raw['submitted_at']} {raw['team']}: {why}")

    for policy in args.policies:
        results = [replay(rows, policy, seed, args.idle_minutes) for seed in args.seeds]
        r0 = results[0]
        print(f"\n=== policy {policy}  (seeds {args.seeds}, idle reaper {args.idle_minutes} min)")
        print(f"jobs {r0['jobs']}, duplicates dropped {r0['duplicates_dropped']}")
        print(
            f"total cost ${statistics.mean(r['total_cost'] for r in results):,.2f} (mean over seeds); "
            f"nodes launched {statistics.mean(r['nodes_launched'] for r in results):.0f}, "
            f"never ready {statistics.mean(r['failed_launches'] for r in results):.0f}"
        )
        print("cost per team (mean over seeds; idle = free GPUs on the team's nodes + startup):")
        print(f"  {'team':<12}{'GPU-h':>8}{'direct $':>10}{'idle $':>9}{'total $':>10}{'idle %':>8}")
        for team in sorted({t for r in results for t in r["cost"]["teams"]}):
            c = {
                k: statistics.mean(r["cost"]["teams"].get(team, {}).get(k, 0) for r in results)
                for k in ("gpu_hours", "direct_cost", "idle_cost", "total_cost")
            }
            print(
                f"  {team:<12}{c['gpu_hours']:>8.0f}{c['direct_cost']:>10.0f}{c['idle_cost']:>9.0f}"
                f"{c['total_cost']:>10.0f}{c['idle_cost'] / c['total_cost']:>8.0%}"
            )
        p = {
            k: statistics.mean(r["cost"]["platform_overhead"][k] for r in results)
            for k in results[0]["cost"]["platform_overhead"]
        }
        print(
            f"  {'(overhead)':<12}{'':>8}{'':>10}{p['total_cost']:>9.0f}{p['total_cost']:>10.0f}"
            f"   (empty nodes {p['idle_cost']:.0f}, failed launches {p['failed_launch_cost']:.0f},"
            f" min billing {p['min_billing_cost']:.0f})"
        )
        print("wait minutes:")
        print("\n".join("  " + line for line in wait_table(results)))


if __name__ == "__main__":
    main()
