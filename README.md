# Job Broker

A small service that takes GPU jobs from teams, runs them on rented cloud nodes, turns idle nodes off,
and tells you what each team cost. It also finds past job failures similar to a new one.

The cloud provider and the clock are simulated, so a full week of jobs replays in a few seconds.

## Run it

1. Install (Python 3.11+):
   ```bash
   python -m venv .venv && . .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Run the tests (about 10 s; the first run downloads a 65 MB embedding model):
   ```bash
   python -m unittest discover -s tests
   ```
3. Replay the week of jobs and compare the two scheduling policies:
   ```bash
   python simulator.py data/01a_trace.csv --seeds 1 2 3
   ```
4. Check the failure search against the labelled questions:
   ```bash
   python eval_retrieval.py -v
   ```
5. Start the API on http://localhost:8000 (interactive docs at `/docs`):
   ```bash
   uvicorn --factory main:default_app
   ```

## Try the API

Time only moves when you move it.

```bash
# 1. Submit a job (the Idempotency-Key makes retries safe)
curl -X POST localhost:8000/job/submit -H 'Idempotency-Key: try-1' -H 'Content-Type: application/json' \
     -d '{"team": "vision", "gpus": 2, "estimated_minutes": 30, "sim_actual_minutes": 20}'

# 2. Move the clock forward an hour: a node starts, the job runs and finishes
curl -X POST localhost:8000/clock/advance -H 'Content-Type: application/json' -d '{"minutes": 60}'

# 3. Look at the job, the nodes and the bill
curl localhost:8000/job/job-1
curl 'localhost:8000/nodes?all=true'
curl localhost:8000/cost

# 4. Ask about a failure
curl -X POST localhost:8000/failures/search -H 'Content-Type: application/json' \
     -d '{"query": "my training job died, GPU memory exhausted"}'
```

| Endpoint | What it does |
|---|---|
| `POST /job/submit` | Submit a job: `team`, `gpus` (1, 2, 4 or 8), `estimated_minutes`, `priority` (low / normal / high). Needs an `Idempotency-Key` header: the same key returns the same job, and the same key with a different body is a 409. In simulation, `sim_actual_minutes` and `sim_outcome` say when and how the job ends. |
| `GET /job/{id}` | State, node, times, minutes waited |
| `GET /jobs?state=&team=` | List jobs |
| `POST /job/{id}/cancel` | Cancel a queued or running job |
| `POST /job/{id}/complete` | Mark a running job `succeeded` or `failed` |
| `GET /queue` | Waiting jobs, in the order they will be tried |
| `GET /nodes?all=` | Nodes: size, free GPUs, which team is on it |
| `GET /cost?from=&to=` | GPU-hours and cost per team, plus platform overhead |
| `GET /clock`, `POST /clock/advance` | Read or move simulated time: `{"minutes": 30}` or `{"to": "<ISO time>"}` |
| `POST /failures/search` | `{"query": "..."}` or `{"log": "..."}`: similar past failures and their fixes |
| `GET /health` | Queue size, running jobs, live nodes |

Settings for the server, through environment variables: `BROKER_DB`, `BROKER_IDLE_MINUTES` (default 10),
`BROKER_POLICY` (`fair` or `priority-fifo`) and `BROKER_SEED`.

## How it decides

**Who goes next (fair share).**
1. A job that has waited more than 2 hours goes first. Nothing jumps ahead of it, so no job waits forever.
2. Otherwise, the team with the fewest GPUs running right now goes next. One team cannot take every node.
3. Inside a team, priority first, then first-come-first-served. A waiting job moves up one priority
   level per hour, so low-priority jobs still run.

**High priority** goes first in its team's queue. It never stops a running job: there is no
checkpointing, so stopping one only wastes the money already spent.

**One team per node** (security). A node only runs one team's jobs at a time. When it empties, any
team can use it. I assume wiping the node's data between teams is instant.

**Nodes.**
- If no node has room, a node is launched, sized to what that team is waiting for.
- When the cluster is getting full, busy teams get 8-GPU nodes, so the 10-node limit isn't used up
  by small nodes.
- A node with no jobs for more than N minutes is turned off (N defaults to 10).
- The cheaper interruptible nodes are not used. Without checkpointing, a reclaimed job restarts
  from zero.

**When the provider fails.**
- If a node type is unavailable, the broker waits 5 minutes before asking for that type again and
  tries another size meanwhile.
- A node that never starts is replaced.
- Nobody needs to step in.

**Who pays.**
- Each team pays for the GPUs it used, plus the free GPUs on its own nodes (the one-team-per-node
  rule is why nobody else could use them), plus the startup time of nodes launched for it.
- Empty nodes waiting to be turned off, failed launches and minimum-billing top-ups are
  *platform overhead*, because the platform team controls the idle timeout.
- Every dollar of the provider's bill is assigned (a test checks this).

**Restarts.** Everything is stored in SQLite, one transaction per step: jobs, nodes, the clock, and
the fake provider's state. A test stops the service mid-run and restarts it; the results are
identical to a run without a restart.

**Finding similar failures.**
- Noise lines that appear in many logs (heartbeats, deprecation warnings) are removed first.
- Two searches are then combined: keyword search (BM25) for exact terms like `NCCL` or `137`, and
  an embedding model for meaning, so "GPU memory exhausted" finds "CUDA out of memory".
- If nothing is close enough, the answer is "no match".
- A past failure with no recorded fix shows the fix of its closest relative, marked as suggested.

## Results

**Week replay** (479 jobs, average of 3 provider seeds; wait in minutes):

| | Fair share (mine) | Priority + first-come (alternative) |
|---|---|---|
| Total cost | $3,712 | $3,558 |
| Wait p50 / p95, all jobs | 6 / 94 | 6 / 74 |
| Wait p95: platform / nlp / forecast / speech / vision | 8 / 8 / 8 / 23 / 103 | 64 / 8 / 8 / 22 / 81 |
| High-priority jobs started within 10 min | 99% | 98% |

- **Fair share protects small teams.** On Wednesday, vision submitted 164 jobs within a few
  minutes, more than the 10-node limit can hold. Under the alternative, the small platform team
  waited up to an hour behind that burst. Under fair share it waited 8 minutes, and vision absorbed
  most of the delay. Overall p95 is higher because vision is half of all jobs.
- **Isolation is the biggest cost.** For most teams, 37–69% of their cost is free GPUs on their own
  nodes. One job estimated at a few hours ran for 46 hours on an 8-GPU node and left 6 GPUs unused
  for two days.
- **The idle timeout matters less.** 5 min costs $3,640, 10 min $3,712 and 30 min $3,874.

**Data problems in the trace:**
- 2 rows asked for 3 and 16 GPUs. They were rejected, as the API would reject them.
- 28 rows were out of order. They were sorted.
- 13 rows were exact duplicates. They were treated as client retries and dropped by the
  idempotency check.

**Failure search** on the 24 labelled questions:

| | Precision@3 | Precision@5 | Unrelated questions answered "no match" |
|---|---|---|---|
| Keywords + embeddings | 0.91 | 0.81 | 6 of 6 (and no real question refused) |
| Keywords only | 0.87 | 0.82 | 0 of 6 |

The "no match" threshold was tuned on these same questions, and the gap is small: unrelated questions
score up to 0.65 and real ones from 0.72. Expect some mistakes on new questions.

## Limits and next steps

- **Simplifications:**
  - The clock moves in 1-minute steps.
  - There is one process and no authentication.
  - Idempotency keys never expire.
- **Next:**
  1. Interruptible nodes for short low-priority jobs.
  2. Prefer a right-sized new node over a much larger empty one, to cut stranded GPUs.
  3. Flag jobs that run far past their estimate.
  4. Alert when a job has waited more than 2 hours.

## Time and AI use

**Time:** roughly 5 hours in total: about 1 hour on scheduling design and roughly 4 hours on code and tests.

**AI use:** I used Claude Code throughout, as a pair programmer.
- **Design:** I started from my own design (a priority queue with a job picker and an idle reaper).
  I talked it through with Claude to refine it, mainly to add fairness between teams and to stop
  low-priority jobs from starving. Claude also helped plan the build.
- **Code:** we wrote the code together in short loops. Claude wrote a piece, I reviewed it, fixed
  what looked wrong or asked for changes, and Claude revised it.
- **Before submitting,** I went through all of the code and the tests myself, and fixed or changed
  anything that was broken, missing or not how I wanted it.
