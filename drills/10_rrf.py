"""D-10: reciprocal rank fusion.

score(d) = sum over rankings of 1 / (k + rank of d), ranks starting at 1. Ranks are used instead of raw scores
because BM25 scores and cosine similarities are on different, unbounded scales, so adding them would let one
retriever dominate. k (60 in the original paper) damps the advantage of the very top ranks.
"""


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


if __name__ == "__main__":
    print(rrf([["a", "b", "c", "d"], ["c", "a", "e", "b"]]))
