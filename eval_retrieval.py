#!/usr/bin/env python

"""Evaluate retrieval on the labelled questions.

    python eval_retrieval.py                      # hybrid (BM25 + embeddings)
    python eval_retrieval.py --bm25-only

Precision@k: for each question with relevant logs, the share of the top k results that are relevant,
averaged over those questions. A question with no relevant logs should get "no match".
"""

import argparse
import json
import os

from retrieval import FailureIndex, load_embedder

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def evaluate(index: FailureIndex, queries: list[dict], verbose: bool = False) -> dict:
    p3, p5, answerable, correct_no_match, unanswerable, false_no_match = [], [], 0, 0, 0, 0
    for q in queries:
        result = index.search(q["query"], k=5)
        ids = [m["id"] for m in result["matches"]]
        expected = set(q["expected_ids"])
        if expected:
            answerable += 1
            false_no_match += result["no_match"]
            p3.append(sum(i in expected for i in ids[:3]) / 3)
            p5.append(sum(i in expected for i in ids[:5]) / 5)
        else:
            unanswerable += 1
            correct_no_match += result["no_match"]
        if verbose:
            hits = "no match" if result["no_match"] else " ".join(("+" if i in expected else "-") + i for i in ids)
            print(f"  {q['qid']} sim={result['best_similarity']}  {hits:<40} {q['query']}")
    return {
        "precision_at_3": round(sum(p3) / len(p3), 3),
        "precision_at_5": round(sum(p5) / len(p5), 3),
        "no_match_correct": f"{correct_no_match}/{unanswerable}",
        "no_match_wrong": f"{false_no_match}/{answerable}",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bm25-only", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    index = FailureIndex.from_file(
        os.path.join(DATA, "01b_failure_logs.jsonl"), None if args.bm25_only else load_embedder()
    )
    with open(os.path.join(DATA, "01c_retrieval_queries.jsonl")) as f:
        queries = [json.loads(line) for line in f if line.strip()]
    print(json.dumps(evaluate(index, queries, args.verbose), indent=2))


if __name__ == "__main__":
    main()
