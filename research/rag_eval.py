"""Offline retrieval evaluation against human-labelled page citations and exact answers."""

import math
import os
import statistics
import time
from findoc.retrieval import ask, retrieve
from research.data import dump
from research.evaluate import load_lines


def evaluate(queries, out, k=5):
    results = []
    for q in load_lines(queries):
        relevant = {(r["id"], r["page"]): r.get("relevance", 1) for r in q["citations"]}
        if not relevant:
            raise ValueError("Le jeu de référence doit contenir des citations")
        hits = retrieve(q["question"], q.get("filters"), k)
        t = time.perf_counter()
        ans = ask(q["question"], q.get("history", []), filters=q.get("filters"))
        ranked = [(r["id"], r["page"]) for r in hits]
        gains = [relevant.get(x, 0) for x in ranked]
        matched = sum(g > 0 for g in gains)

        def dcg(g):
            return sum((2**v - 1) / math.log2(i + 2) for i, v in enumerate(g))

        cites = {(r["id"], r["page"]) for r in ans["citations"]}
        snippets = q.get("accepted_passages", [])
        results.append(
            dict(
                recall=matched / len(relevant),
                precision=matched / k,
                mrr=next((1 / i for i, v in enumerate(gains, 1) if v), 0),
                ndcg=dcg(gains) / dcg(sorted(relevant.values(), reverse=True)[:k]),
                citation_correctness=len(cites & relevant.keys()) / len(cites)
                if cites
                else 0,
                groundedness=any(s in ans["answer"] for s in snippets)
                if snippets
                else None,
                numerical_correctness=ans["answer"] == q["expected_answer"]
                if "expected_answer" in q
                else None,
                latency_ms=(time.perf_counter() - t) * 1000,
            )
        )
    if not results:
        raise ValueError("Aucune question annotée")
    report = {
        k: statistics.mean(vals)
        if (vals := [r[k] for r in results if r[k] is not None])
        else None
        for k in results[0]
    }
    dump(
        out,
        dict(
            embedding=os.getenv("FINDOC_EMBEDDING"),
            reranker=os.getenv("FINDOC_RERANKER"),
            k=k,
            metrics=report,
            examples=results,
        ),
    )
    return report


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("queries")
    p.add_argument("out")
    p.add_argument("--k", type=int, default=5)
    a = p.parse_args()
    print(evaluate(a.queries, a.out, a.k))
