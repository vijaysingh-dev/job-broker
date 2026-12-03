"""HTTP API for the Job Broker.

Run:  uvicorn --factory main:default_app
      settings via env: BROKER_DB (default broker.db), BROKER_SEED, BROKER_IDLE_MINUTES, BROKER_POLICY (fair | priority-fifo)
"""

import os
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from pydantic import BaseModel, Field

from constants import FINISHED_STATES, JobState, to_iso, to_ts
from engine import Conflict, Engine, NotFound
from idempotency import require_idempotency_key
from node_provider import NodeProvider
from retrieval import FailureIndex, load_embedder
from scheduling import POLICIES
from store import Store


class JobRequest(BaseModel):
    team: str = Field(min_length=1)
    gpus: Literal[1, 2, 4, 8]
    estimated_minutes: int = Field(gt=0)
    priority: Literal["low", "normal", "high"] = "normal"
    # Simulation only: if set, the simulated clock ends the job after this many minutes of running.
    # If not set, the job runs until POST /job/{id}/complete or /cancel.
    sim_actual_minutes: int | None = Field(default=None, gt=0)
    sim_outcome: Literal["succeeded", "failed", "cancelled"] | None = None


class CompleteRequest(BaseModel):
    outcome: Literal["succeeded", "failed"]


class SearchRequest(BaseModel):
    query: str | None = None  # a free-text question
    log: str | None = None  # or a failed job's log
    k: int = Field(default=5, ge=1, le=20)


class AdvanceRequest(BaseModel):
    minutes: int | None = Field(default=None, gt=0)
    to: str | None = None


def job_view(job: dict, now: int) -> dict:
    # Wait = submit until start; for a job cancelled while queued, until it was cancelled.
    wait_end = job["started_at"] or job["ended_at"] or now
    return {
        "id": job["id"],
        "team": job["team"],
        "gpus": job["gpus"],
        "estimated_minutes": job["estimated_minutes"],
        "priority": job["priority"],
        "state": job["state"],
        "node_id": job["node_id"],
        "submitted_at": to_iso(job["submitted_at"]),
        "started_at": to_iso(job["started_at"]),
        "ended_at": to_iso(job["ended_at"]),
        "wait_minutes": round((wait_end - job["submitted_at"]) / 60, 1),
    }


def node_view(node: dict) -> dict:
    return {
        "id": node["id"],
        "type": node["type"],
        "gpus": node["gpus"],
        "free_gpus": node["free_gpus"],
        "state": node["state"],
        "team": node["team"],
        "launched_at": to_iso(node["launched_at"]),
        "ready_at": to_iso(node["ready_at"]),
        "idle_since": to_iso(node["idle_since"]),
        "ended_at": to_iso(node["ended_at"]),
    }


FAILURE_LOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "01b_failure_logs.jsonl")


def create_app(engine: Engine, failure_index: FailureIndex | None = None) -> FastAPI:
    """`failure_index` is built on the first search if not given (loading the model takes a moment)."""
    app = FastAPI(title="Job Broker")
    app.state.engine = engine
    app.state.failure_index = failure_index

    def not_found(e):
        return HTTPException(status_code=404, detail=str(e))

    @app.post("/job/submit", status_code=201)
    def submit_job(req: JobRequest, response: Response, idempotency_key: str = Depends(require_idempotency_key)):
        try:
            job, created = engine.submit(req.model_dump(), idempotency_key)
        except Conflict as e:
            raise HTTPException(status_code=409, detail=str(e))
        if not created:
            response.status_code = 200
        return job_view(job, engine.now)

    @app.get("/job/{job_id}")
    def get_job(job_id: str):
        try:
            return job_view(engine.get_job(job_id), engine.now)
        except NotFound as e:
            raise not_found(e)

    @app.get("/jobs")
    def list_jobs(state: str | None = None, team: str | None = None, limit: int = 100):
        return [job_view(j, engine.now) for j in engine.list_jobs(state, team, limit)]

    @app.post("/job/{job_id}/cancel")
    def cancel_job(job_id: str):
        try:
            return job_view(engine.cancel(job_id), engine.now)
        except NotFound as e:
            raise not_found(e)
        except Conflict as e:
            raise HTTPException(status_code=409, detail=str(e))

    @app.post("/job/{job_id}/complete")
    def complete_job(job_id: str, body: CompleteRequest):
        try:
            return job_view(engine.complete(job_id, body.outcome), engine.now)
        except NotFound as e:
            raise not_found(e)
        except Conflict as e:
            raise HTTPException(status_code=409, detail=str(e))

    @app.get("/queue")
    def queue():
        return [job_view(j, engine.now) for j in engine.queue()]

    @app.get("/nodes")
    def nodes(all: bool = False):
        return [node_view(n) for n in engine.nodes(include_ended=all)]

    @app.get("/cost")
    def cost(from_: str | None = Query(default=None, alias="from"), to: str | None = None):
        try:
            start = to_ts(from_) if from_ else None
            end = to_ts(to) if to else None
        except ValueError:
            raise HTTPException(status_code=400, detail="from/to must be ISO 8601 times")
        report = engine.cost(start, end)
        return {**report, "from": to_iso(report["from"]), "to": to_iso(report["to"]), "currency": "USD"}

    @app.get("/clock")
    def clock():
        return {"now": to_iso(engine.now)}

    @app.post("/clock/advance")
    def advance(body: AdvanceRequest):
        if (body.minutes is None) == (body.to is None):
            raise HTTPException(status_code=400, detail="give exactly one of 'minutes' or 'to'")
        target = engine.now + body.minutes * 60 if body.minutes else to_ts(body.to)
        if target < engine.now:
            raise HTTPException(status_code=400, detail="the clock cannot go backwards")
        engine.advance_to(target)
        return {"now": to_iso(engine.now)}

    @app.post("/failures/search")
    def search_failures(body: SearchRequest):
        if (body.query is None) == (body.log is None):
            raise HTTPException(status_code=400, detail="give exactly one of 'query' or 'log'")
        if app.state.failure_index is None:
            app.state.failure_index = FailureIndex.from_file(FAILURE_LOGS, load_embedder())
        return app.state.failure_index.search(body.query or body.log, k=body.k)

    @app.get("/health")
    def health():
        jobs = engine.list_jobs(limit=10**9)
        return {
            "now": to_iso(engine.now),
            "queued": sum(j["state"] == JobState.QUEUED.value for j in jobs),
            "running": sum(j["state"] == JobState.RUNNING.value for j in jobs),
            "finished": sum(j["state"] in {s.value for s in FINISHED_STATES} for j in jobs),
            "nodes_alive": len(engine.nodes()),
        }

    return app


def build_engine(db_path: str, seed: int = 1, idle_minutes: int = 10, policy: str = "fair") -> Engine:
    store = Store(db_path)
    return Engine(store, NodeProvider(store, seed), POLICIES[policy](), idle_minutes=idle_minutes)


def default_app() -> FastAPI:
    return create_app(
        build_engine(
            os.environ.get("BROKER_DB", "broker.db"),
            seed=int(os.environ.get("BROKER_SEED", 1)),
            idle_minutes=int(os.environ.get("BROKER_IDLE_MINUTES", 10)),
            policy=os.environ.get("BROKER_POLICY", "fair"),
        )
    )
