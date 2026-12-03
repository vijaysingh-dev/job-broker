"""Run from the project root:  python -m unittest discover -s tests -v"""

import json
import os
import tempfile
import unittest

from fastapi.testclient import TestClient

from constants import MAX_NODES, to_ts
from engine import Conflict, Engine
from main import FAILURE_LOGS, create_app
from node_provider import NodeProvider
from scheduling import FairShare, PriorityFifo, effective_priority
from retrieval import FailureIndex, load_embedder
from simulator import load_trace, new_engine, replay, run_to_end, submit_rows, summarize
from store import Store

START = to_ts("2025-03-03T00:00:00Z")
TRACE = os.path.join(os.path.dirname(__file__), "..", "data", "01a_trace.csv")


OPEN_STORES = []


def tearDownModule():
    for store in OPEN_STORES:
        store.close()


def make_engine(db=":memory:", policy=None, failure_rate=0.0, outage_rate=0.0, idle_minutes=10, seed=1):
    store = Store(db)
    OPEN_STORES.append(store)
    provider = NodeProvider(store, seed, launch_failure_rate=failure_rate, outage_start_rate=outage_rate)
    return Engine(store, provider, policy or FairShare(), idle_minutes=idle_minutes)


def job(team="a", gpus=1, minutes=30, priority="normal", outcome="succeeded"):
    return {"team": team, "gpus": gpus, "estimated_minutes": minutes, "priority": priority,
            "sim_actual_minutes": minutes, "sim_outcome": outcome}


def assert_one_team_per_node(test, engine):
    rows = engine.store.all("SELECT node_id, COUNT(DISTINCT team) AS teams FROM jobs "
                            "WHERE state = 'running' GROUP BY node_id")
    for r in rows:
        test.assertEqual(r["teams"], 1, f"two teams on {r['node_id']}")


class TestSubmitAndIdempotency(unittest.TestCase):
    def test_same_key_returns_same_job(self):
        e = make_engine()
        first, created1 = e.submit(job(), "key-1")
        again, created2 = e.submit(job(), "key-1")
        self.assertTrue(created1)
        self.assertFalse(created2)
        self.assertEqual(first["id"], again["id"])
        self.assertEqual(len(e.list_jobs()), 1)

    def test_same_key_different_request_is_conflict(self):
        e = make_engine()
        e.submit(job(gpus=1), "key-1")
        with self.assertRaises(Conflict):
            e.submit(job(gpus=2), "key-1")


class TestLifecycle(unittest.TestCase):
    def test_queued_running_succeeded(self):
        e = make_engine()
        j, _ = e.submit(job(minutes=30), "k")
        self.assertEqual(j["state"], "queued")
        self.assertEqual(len(e.nodes()), 1)            # a node was launched for it
        e.advance_to(START + 9 * 60)                   # nodes are ready within 8 minutes
        j = e.get_job(j["id"])
        self.assertEqual(j["state"], "running")
        e.advance_to(j["started_at"] + 30 * 60)
        self.assertEqual(e.get_job(j["id"])["state"], "succeeded")

    def test_failed_outcome_from_trace(self):
        e = make_engine()
        j, _ = e.submit(job(minutes=5, outcome="failed"), "k")
        e.advance_to(START + 20 * 60)
        self.assertEqual(e.get_job(j["id"])["state"], "failed")

    def test_cancel_queued_and_running(self):
        e = make_engine()
        queued, _ = e.submit(job(), "k1")
        self.assertEqual(e.cancel(queued["id"])["state"], "cancelled")
        with self.assertRaises(Conflict):
            e.cancel(queued["id"])                     # already finished

        running, _ = e.submit(job(), "k2")
        e.advance_to(START + 9 * 60)
        node_id = e.get_job(running["id"])["node_id"]
        self.assertEqual(e.cancel(running["id"])["state"], "cancelled")
        node = next(n for n in e.nodes() if n["id"] == node_id)
        self.assertIsNone(node["team"])                # tag cleared, idle clock started
        self.assertEqual(node["free_gpus"], node["gpus"])

    def test_complete_by_api_call(self):
        e = make_engine()
        j, _ = e.submit({**job(), "sim_actual_minutes": None}, "k")
        with self.assertRaises(Conflict):
            e.complete(j["id"], "succeeded")           # not running yet
        e.advance_to(START + 9 * 60)
        self.assertEqual(e.complete(j["id"], "failed")["state"], "failed")


class TestNodes(unittest.TestCase):
    def test_reaper_terminates_after_idle_minutes(self):
        e = make_engine(idle_minutes=10)
        j, _ = e.submit(job(minutes=5), "k")
        e.advance_to(START + 9 * 60)
        end = e.get_job(j["id"])["started_at"] + 5 * 60
        e.advance_to(end + 10 * 60)
        self.assertEqual(len(e.nodes()), 1)            # idle exactly 10 minutes: kept
        e.advance_to(end + 11 * 60)
        self.assertEqual(len(e.nodes()), 0)            # more than 10 minutes: terminated

    def test_jobs_share_a_node_only_within_a_team(self):
        e = make_engine()
        a1, _ = e.submit(job(team="a", gpus=2, minutes=60), "a1")
        e.advance_to(START + 9 * 60)
        a2, _ = e.submit(job(team="a", gpus=1, minutes=60), "a2")
        b1, _ = e.submit(job(team="b", gpus=1, minutes=60), "b1")
        e.advance_to(START + 20 * 60)
        a1, a2, b1 = (e.get_job(x["id"]) for x in (a1, a2, b1))
        self.assertEqual(a1["node_id"], a2["node_id"])  # same team packs onto the 4-GPU node
        self.assertNotEqual(b1["node_id"], a1["node_id"])
        assert_one_team_per_node(self, e)

    def test_capacity_outage_does_not_stop_the_system(self):
        e = make_engine(outage_rate=1.0)               # every launch fails with CapacityUnavailable
        j, _ = e.submit(job(), "k")
        e.advance_to(START + 30 * 60)
        self.assertEqual(e.get_job(j["id"])["state"], "queued")
        self.assertEqual(len(e.nodes()), 0)
        e.provider.outage_start_rate = 0.0             # provider recovers
        e.advance_to(START + 4 * 3600)                 # outages last at most an hour
        self.assertNotEqual(e.get_job(j["id"])["state"], "queued")

    def test_node_that_never_becomes_ready_is_replaced(self):
        e = make_engine(failure_rate=1.0)
        j, _ = e.submit(job(), "k")
        e.advance_to(START + 14 * 60)
        e.provider.launch_failure_rate = 0.0           # the next launch will work
        e.advance_to(START + 15 * 60)                  # provider reports the first launch failed
        self.assertEqual(e.store.one("SELECT COUNT(*) AS n FROM nodes WHERE state = 'failed'")["n"], 1)
        e.advance_to(START + 30 * 60)
        self.assertEqual(e.get_job(j["id"])["state"], "running")

    def test_never_more_than_max_nodes(self):
        e = make_engine()
        for i in range(30):
            e.submit(job(team=f"t{i}", gpus=8, minutes=120), f"k{i}")
        for minute in range(1, 200):
            e.advance_to(START + minute * 60)
            self.assertLessEqual(len(e.nodes()), MAX_NODES)


class TestPolicy(unittest.TestCase):
    def q(self, seq, team, priority="normal", submitted=START):
        return {"seq": seq, "team": team, "priority": priority, "submitted_at": submitted}

    def test_team_with_fewest_running_gpus_goes_first(self):
        queued = [self.q(1, "big"), self.q(2, "small")]
        self.assertEqual(FairShare().pick(queued, {"big": 16}, START)["team"], "small")
        self.assertEqual(PriorityFifo().pick(queued, {"big": 16}, START)["team"], "big")

    def test_priority_then_fifo_inside_a_team(self):
        queued = [self.q(1, "a", "low"), self.q(2, "a", "high"), self.q(3, "a", "high")]
        self.assertEqual(FairShare().pick(queued, {}, START)["seq"], 2)

    def test_aging_lifts_low_priority_but_not_past_high(self):
        low = self.q(1, "a", "low")
        self.assertEqual(effective_priority(low, START), 3)
        self.assertEqual(effective_priority(low, START + 3600), 2)
        self.assertEqual(effective_priority(low, START + 10 * 3600), 1)   # capped at high

    def test_overdue_job_goes_first_across_teams(self):
        old_low = self.q(1, "busy", "low", submitted=START)
        new_high = self.q(2, "idle", "high", submitted=START + 2 * 3600)
        now = START + 2 * 3600
        self.assertEqual(FairShare().pick([new_high, old_low], {"busy": 32}, now)["seq"], 1)
        self.assertTrue(FairShare().blocks_others(old_low, now))

    def test_low_priority_is_not_starved_by_a_stream_of_normal_jobs(self):
        e = make_engine()
        low, _ = e.submit(job(team="a", priority="low", minutes=30), "low")
        for i in range(60):   # team a keeps submitting normal jobs every 5 minutes
            e.advance_to(START + i * 5 * 60)
            e.submit(job(team="a", gpus=8, minutes=60), f"n{i}")
        e.advance_to(START + 6 * 3600)
        low = e.get_job(low["id"])
        self.assertIsNotNone(low["started_at"])
        self.assertLess(low["started_at"] - low["submitted_at"], 3 * 3600)


class TestRestart(unittest.TestCase):
    def test_restart_mid_run_gives_identical_results(self):
        rows = load_trace(TRACE)[0][:150]
        with tempfile.TemporaryDirectory() as d:
            straight = replay(rows, "fair", db=os.path.join(d, "a.db"))

            db = os.path.join(d, "b.db")
            e = new_engine(db, "fair", 1, 10, rows[0]["at"])
            OPEN_STORES.append(e.store)
            submit_rows(e, rows[:75])
            clock, alive = e.now, [n["id"] for n in e.nodes()]
            self.assertTrue(alive)                          # nodes are up and jobs are running
            e.store.close()                                 # stop the service

            e = new_engine(db, "fair", 1, 10, rows[0]["at"])  # start it again
            self.assertEqual(e.now, clock)                  # clock resumes where it stopped
            self.assertEqual([n["id"] for n in e.nodes()], alive)
            submit_rows(e, rows[75:])
            run_to_end(e)
            restarted = summarize(e)

        self.assertEqual(restarted["total_cost"], straight["total_cost"])
        self.assertEqual(restarted["waits"], straight["waits"])
        self.assertEqual(restarted["nodes_launched"], straight["nodes_launched"])


class TestCost(unittest.TestCase):
    def test_single_job_is_split_correctly(self):
        e = make_engine()
        j, _ = e.submit(job(team="a", gpus=2, minutes=30), "k")   # 2 GPUs on a 4-GPU gpu-m ($4.50/h)
        e.advance_to(START + 3 * 3600)
        j = e.get_job(j["id"])
        node = e.nodes(include_ended=True)[0]
        report = e.cost()
        a = report["teams"]["a"]
        gpu_hour = 4.50 / 4
        self.assertAlmostEqual(a["gpu_hours"], 1.0)                      # 2 GPUs x 0.5 h
        self.assertAlmostEqual(a["direct_cost"], 2 * gpu_hour * 0.5, places=2)
        startup = (node["ready_at"] - node["launched_at"]) / 3600 * 4.50
        stranded = 2 * gpu_hour * 0.5                                   # 2 free GPUs on a's node
        self.assertAlmostEqual(a["idle_cost"], round(startup + stranded, 2), places=2)
        empty = (node["ended_at"] - j["ended_at"] + j["started_at"] - node["ready_at"]) / 3600 * 4.50
        self.assertAlmostEqual(report["platform_overhead"]["idle_cost"], round(empty, 2), places=2)
        self.assertAlmostEqual(report["total_cost"], e.provider.bill(e.now), places=1)

    def test_every_dollar_is_attributed_and_windows_add_up(self):
        rows = load_trace(TRACE)[0][:150]
        e = new_engine(":memory:", "fair", 1, 10, rows[0]["at"])
        OPEN_STORES.append(e.store)
        submit_rows(e, rows)
        run_to_end(e)
        whole = e.cost()
        self.assertAlmostEqual(whole["total_cost"], e.provider.bill(e.now), places=1)

        mid = (whole["from"] + whole["to"]) // 2
        first, second = e.cost(end=mid), e.cost(start=mid)
        self.assertAlmostEqual(first["total_cost"] + second["total_cost"], whole["total_cost"], places=1)
        for team, t in whole["teams"].items():
            parts = sum(r["teams"].get(team, {}).get("gpu_hours", 0) for r in (first, second))
            self.assertAlmostEqual(parts, t["gpu_hours"], places=1)


class TestReplay(unittest.TestCase):
    def test_trace_problems_are_handled(self):
        rows, rejected = load_trace(TRACE)
        self.assertEqual(sorted(r["gpus"] for r, _ in rejected), ["16", "3"])
        self.assertEqual([r["at"] for r in rows], sorted(r["at"] for r in rows))
        result = replay(rows, "fair")
        self.assertEqual(result["duplicates_dropped"], 13)
        self.assertGreater(result["total_cost"], 0)


class TestApi(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app(make_engine()))

    def test_submit_get_cancel_and_views(self):
        body = {"team": "a", "gpus": 1, "estimated_minutes": 30}
        r = self.client.post("/job/submit", json=body, headers={"Idempotency-Key": "x"})
        self.assertEqual(r.status_code, 201)
        job_id = r.json()["id"]
        r2 = self.client.post("/job/submit", json=body, headers={"Idempotency-Key": "x"})
        self.assertEqual((r2.status_code, r2.json()["id"]), (200, job_id))
        r3 = self.client.post("/job/submit", json={**body, "gpus": 2}, headers={"Idempotency-Key": "x"})
        self.assertEqual(r3.status_code, 409)

        self.assertEqual(self.client.get(f"/job/{job_id}").json()["state"], "queued")
        self.assertEqual([j["id"] for j in self.client.get("/queue").json()], [job_id])
        self.assertEqual(len(self.client.get("/nodes").json()), 1)
        self.client.post("/clock/advance", json={"minutes": 9})
        self.assertEqual(self.client.get(f"/job/{job_id}").json()["state"], "running")
        self.assertEqual(self.client.post(f"/job/{job_id}/cancel").json()["state"], "cancelled")
        self.assertEqual(self.client.post(f"/job/{job_id}/cancel").status_code, 409)
        self.assertEqual(self.client.get("/job/nope").status_code, 404)
        cost = self.client.get("/cost").json()
        self.assertIn("a", cost["teams"])
        self.assertEqual(self.client.get("/cost?from=yesterday").status_code, 400)

    def test_invalid_requests(self):
        ok = {"team": "a", "gpus": 1, "estimated_minutes": 30}
        self.assertEqual(self.client.post("/job/submit", json=ok).status_code, 400)   # no key
        bad = self.client.post("/job/submit", json={**ok, "gpus": 3}, headers={"Idempotency-Key": "y"})
        self.assertEqual(bad.status_code, 422)


if __name__ == "__main__":
    unittest.main()


class TestRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bm25 = FailureIndex.from_file(FAILURE_LOGS, embedder=None)

    def test_noise_lines_are_removed(self):
        self.assertNotIn("heartbeat", self.bm25.clean("DEBUG heartbeat ok\nNCCL error: unhandled system error"))
        self.assertIn("NCCL", self.bm25.clean("DEBUG heartbeat ok\nNCCL error: unhandled system error"))

    def test_pasted_log_finds_same_cause(self):
        log = "INFO epoch 3 started\nDEBUG heartbeat ok\nOSError: [Errno 28] No space left on device"
        top = self.bm25.search(log, k=3)["matches"]
        self.assertTrue(all("Scratch disk full" in m["resolution"] for m in top))

    def test_log_without_fix_gets_a_suggested_one(self):
        result = self.bm25.search("Container exited with code 137 (OOMKilled)", k=5)
        no_fix = [m for m in result["matches"] if m["resolution"] is None]
        self.assertTrue(no_fix)
        self.assertIn("batch size", no_fix[0]["suggested_resolution"]["resolution"])

    def test_hybrid_quality_on_labelled_questions(self):
        embedder = load_embedder()
        if embedder is None:
            self.skipTest("embedding model unavailable (offline?)")
        from eval_retrieval import evaluate
        with open(os.path.join(os.path.dirname(FAILURE_LOGS), "01c_retrieval_queries.jsonl")) as f:
            queries = [json.loads(line) for line in f]
        scores = evaluate(FailureIndex.from_file(FAILURE_LOGS, embedder), queries)
        self.assertGreaterEqual(scores["precision_at_3"], 0.85)
        self.assertEqual(scores["no_match_correct"], "6/6")
        self.assertEqual(scores["no_match_wrong"], "0/18")

    def test_api(self):
        client = TestClient(create_app(make_engine(), failure_index=self.bm25))
        r = client.post("/failures/search", json={"query": "NCCL timeout in all-reduce", "k": 3})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.json()["matches"]), 3)
        self.assertEqual(client.post("/failures/search", json={}).status_code, 400)
