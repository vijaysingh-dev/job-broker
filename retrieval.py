"""Find past failures similar to a failed job's log or a free-text question.

Hybrid search, all in memory (59 logs embed in about a second):
  1. Clean: drop log lines that appear in many logs (heartbeats, deprecation warnings, ...).
     Numbers are ignored when comparing lines, so "slow dataloader: 7981 ms" and "...: 3625 ms" match.
  2. Index each log as its cleaned text + its resolution (the resolution is written in plain words,
     which helps everyday questions).
  3. Two rankings:
       - BM25 (keywords): exact terms like "NCCL", "137", "libcudnn";
       - dense embeddings (meaning): "GPU memory exhausted" ~ "CUDA out of memory".
     Fused with reciprocal rank fusion: score = sum of 1 / (60 + rank), so no score scaling is needed.
  4. No match: if the closest log by meaning is below a similarity threshold, return nothing.
  5. A log with no recorded fix gets the fix of its most similar log that has one, marked "suggested".

If the embedding model cannot be loaded (e.g. offline on first run), search falls back to BM25 only.

Walk-through for the question "my training job died, GPU memory exhausted":
  clean      -> unchanged (it is one line, not log noise)
  BM25       -> logs with "gpu", "memory", "training" rank high
  embeddings -> "CUDA out of memory" / "OOMKilled" logs are closest in meaning (best similarity 0.745)
  0.745 >= 0.70 -> it is a match; fuse the two rankings -> F001, F004, F005, F910, F002
  F910 has no fix -> it shows the fix of its closest log with one ("Reduce batch size ...")
"""

import json
import math
import os
import re
from collections import Counter

NOISE_SHARE = 0.10  # a line pattern found in more than 10% of logs is noise
RRF_K = 60  # the usual constant for reciprocal rank fusion
NO_MATCH_BELOW = 0.70  # cosine similarity of the best match; tuned on 01c, see eval_retrieval.py
MODEL = "BAAI/bge-small-en-v1.5"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache", "models")


# Common English words that carry no meaning for matching ("times out" must not match "out of memory").
STOPWORDS = set(
    """a about after all an and any are as at be been but by can cannot could did do does
for from had has have how i if in into is it its my no not of on or our out over so some than that the
then there these this to too up was we were what when where which while who why will with would you
your""".split()
)


# Lowercase words and numbers, without stopwords.
#   "Container exited with code 137 (OOMKilled)" -> ["container", "exited", "code", "137", "oomkilled"]
def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z]+|\d+", text.lower()) if t not in STOPWORDS]


# The shape of a log line, with numbers replaced, so lines that differ only in numbers are equal.
#   "WARN slow dataloader: 7981 ms per batch" -> "WARN slow dataloader: # ms per batch"
#   "INFO epoch 40 started"                   -> "INFO epoch # started"
def line_pattern(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip())


# BM25: the standard keyword ranking. A log scores higher when it contains the query's words,
# especially RARE words (idf), several times (tf, with diminishing returns), in a SHORT log.
#   "nccl" appears in a handful of logs -> high idf, a strong signal
#   "gpu"  appears in many logs     -> low idf, a weak signal
# k1 = 1.2 limits how much repeating a word helps; b = 0.75 is how much long logs are penalised.
class BM25:
    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.docs = [Counter(tokenize(d)) for d in docs]  # per log: {"nccl": 2, "error": 1, ...}
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_length = sum(self.lengths) / len(docs)
        df = Counter(term for d in self.docs for term in d)  # in how many logs each word appears
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    # One score per log, in the same order as the logs. 0 = no shared word.
    def scores(self, query: str) -> list[float]:
        terms = set(tokenize(query))
        out = []
        for doc, length in zip(self.docs, self.lengths):
            s = 0.0
            for t in terms & doc.keys():  # only words the query and this log share
                tf = doc[t]
                s += (
                    self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.avg_length))
                )
            out.append(s)
        return out


class Embedder:
    """Small sentence-embedding model (ONNX, no PyTorch). Vectors are normalised, so dot = cosine."""

    def __init__(self, model: str = MODEL):
        from fastembed import TextEmbedding  # imported here so BM25-only use works without the package

        self.model = TextEmbedding(model, cache_dir=CACHE_DIR)  # downloads 65 MB the first time

    # One 384-number vector per text -> a (n_texts x 384) matrix.
    def documents(self, texts: list[str]):
        import numpy as np

        return np.array(list(self.model.passage_embed(texts)))

    # Questions get the model's "query" form (bge adds a short instruction in front of the text).
    def query(self, text: str):
        return next(iter(self.model.query_embed([text])))


def load_embedder() -> Embedder | None:
    try:
        return Embedder()
    except Exception as e:  # no package, no network on first run, ...
        print(f"retrieval: embedding model unavailable ({e}); using BM25 only")
        return None


class FailureIndex:
    # Ingestion: everything is computed once, when the index is built.
    def __init__(self, records: list[dict], embedder: Embedder | None):
        self.records = records
        logs = [r["log"] for r in records]
        # Learn the noise from the data: count in how many logs each line pattern appears.
        #   "DEBUG heartbeat ok" in 33 of 59 logs -> 33 > 5.9 (10%) -> noise
        #   "NCCL error: unhandled system error, NCCL version #.#.x" in 1 log -> kept
        # The set {...} counts a pattern once per log, even if the log repeats it.
        counts = Counter(p for log in logs for p in {line_pattern(l) for l in log.splitlines()})
        self.noise = {p for p, c in counts.items() if c > NOISE_SHARE * len(logs)}
        # What gets indexed: cleaned log + resolution, e.g.
        #   "NCCL error: unhandled system error, NCCL version 2.16.x\n
        #    Multi-GPU communication timeout: check node interconnect health ..."
        texts = [self.clean(r["log"]) + "\n" + r["resolution"] for r in records]
        self.bm25 = BM25(texts)
        self.embedder = embedder
        self.vectors = embedder.documents(texts) if embedder else None
        self.suggested = self._suggest_missing_resolutions()

    @classmethod
    def from_file(cls, path: str, embedder: Embedder | None = None) -> "FailureIndex":
        with open(path) as f:
            records = [json.loads(line) for line in f if line.strip()]  # one JSON object per line
        return cls(records, embedder)

    # Drop the noise lines learned above.
    #   "DEBUG heartbeat ok\nINFO epoch 3 started\nOSError: No space left on device"
    #   -> "OSError: No space left on device"
    def clean(self, log: str) -> str:
        return "\n".join(l for l in log.splitlines() if line_pattern(l) not in self.noise)

    # F910 (CUDA out of memory, no fix recorded) -> its closest log with a fix is F003
    #   -> self.suggested = {index of F910: index of F003, ...}
    def _suggest_missing_resolutions(self) -> dict[int, int]:
        """For each log with no fix: index of its most similar log that has one."""
        out = {}
        for i, r in enumerate(self.records):
            if r["resolution"].strip():
                continue
            if self.vectors is not None:
                sims = self.vectors @ self.vectors[i]  # similarity of log i to every log
            else:
                sims = self.bm25.scores(self.clean(r["log"]))
            candidates = [j for j in range(len(self.records)) if j != i and self.records[j]["resolution"].strip()]
            out[i] = max(candidates, key=lambda j: sims[j])
        return out

    def search(self, text: str, k: int = 5) -> dict:
        """Returns {"matches": [...], "no_match": bool}. `text` is a question or a pasted log."""
        # A pasted log is cleaned like the stored ones. If everything was noise, search the raw text.
        query = self.clean(text) or text
        rankings = [self.bm25.scores(query)]
        best_similarity = None
        if self.vectors is not None:
            sims = self.vectors @ self.embedder.query(query)  # cosine to each of the 59 logs
            best_similarity = float(sims.max())
            # On the labelled questions: unrelated ones top out at 0.65, real ones start at 0.72.
            #   "how do I reset my account password" -> best 0.597 -> no match
            if best_similarity < NO_MATCH_BELOW:
                return {"matches": [], "no_match": True, "best_similarity": round(best_similarity, 3)}
            rankings.append(list(sims))
        elif max(rankings[0]) == 0:  # BM25 only: no shared word at all
            return {"matches": [], "no_match": True, "best_similarity": None}

        # Reciprocal rank fusion: only the positions matter, never the raw scores.
        #   F025 is 1st in BM25 and 3rd in embeddings -> 1/61 + 1/63 = 0.0323
        #   F001 is 2nd in BM25 and 9th in embeddings -> 1/62 + 1/69 = 0.0306
        #   -> F025 ranks above F001
        fused = [0.0] * len(self.records)
        for scores in rankings:
            order = sorted(range(len(scores)), key=lambda i: -scores[i])
            for rank, i in enumerate(order, start=1):
                fused[i] += 1 / (RRF_K + rank)
        top = sorted(range(len(fused)), key=lambda i: -fused[i])[:k]
        return {
            "matches": [self._result(i, fused[i]) for i in top],
            "no_match": False,
            "best_similarity": None if best_similarity is None else round(best_similarity, 3),
        }

    # One result, e.g.
    #   {"id": "F910", "team": "platform", "score": 0.0315, "log": "torch.cuda.OutOfMemoryError: ...",
    #    "resolution": None,
    #    "suggested_resolution": {"from": "F003", "resolution": "Reduce batch size or ..."}}
    def _result(self, i: int, score: float) -> dict:
        r = self.records[i]
        out = {
            "id": r["id"],
            "team": r["team"],
            "score": round(score, 4),
            "log": self.clean(r["log"]),
            "resolution": r["resolution"] or None,
        }
        if i in self.suggested:
            j = self.suggested[i]
            out["suggested_resolution"] = {"from": self.records[j]["id"], "resolution": self.records[j]["resolution"]}
        return out
