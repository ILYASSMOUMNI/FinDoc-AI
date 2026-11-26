"""Evaluate retrieval variants on the same independent validation questions."""

import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from research.data import rows, dump, digest
from research.rag_eval import evaluate
from research.evaluate import key, load_lines
from findoc import store
from findoc.retrieval import encoder


def benchmark(root, ocr_file, out, models=(), reranker=None, limit=40):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    predictions = load_lines(ocr_file)
    sha = digest(root / "pages.jsonl")
    if any(
        p["split"] != "validation" or p.get("manifest_sha256") != sha
        for p in predictions
    ):
        raise ValueError("Version ou partition OCR incorrecte")
    evidence = {key(p): p for p in predictions}
    docs = defaultdict(list)
    for r in rows(root):
        if r["split"] == "validation" and key(r) in evidence:
            docs[r["doc_id"]].append(r)
    questions = []
    with tempfile.TemporaryDirectory() as tmp:
        old = {
            k: os.environ.get(k)
            for k in ("FINDOC_HOME", "FINDOC_EMBEDDING", "FINDOC_RERANKER")
        }
        try:
            os.environ["FINDOC_HOME"] = tmp
            store.initialize()
            with store.db() as c:
                for uid, pages in docs.items():
                    # Store actual OCR for retrieval. Semantic ground truth comes from the independent annotations.
                    did = c.execute(
                        "INSERT INTO documents(digest,name,mode,status) VALUES(?,?,?,?)",
                        (uid, uid, "fast", "review"),
                    ).lastrowid
                    c.executemany(
                        "INSERT INTO pages(doc_id,page,body) VALUES(?,?,?)",
                        [(did, r["page"], evidence[key(r)]["text"]) for r in pages],
                    )
                    number = next(
                        (
                            r["fields"].get("invoice_number")
                            for r in pages
                            if r["fields"].get("invoice_number")
                        ),
                        None,
                    )
                    if number and len(questions) < limit:
                        phrase = (
                            "Retrouver la facture "
                            if pages[0]["language"] == "fr"
                            else "Find invoice "
                        )
                        questions.append(
                            dict(
                                question=phrase + number,
                                citations=[
                                    dict(id=did, page=r["page"])
                                    for r in pages
                                    if "invoice_number" in r["fields"]
                                ],
                                accepted_passages=[number],
                            )
                        )
            if not questions:
                raise ValueError("Aucune question de référence créée")
            qfile = out / "queries.jsonl"
            qfile.write_text("\n".join(map(json.dumps, questions)), encoding="utf8")
            reports = {}
            for model in (None, *models):
                for rerank in [False, True] if model and reranker else [False]:
                    encoder.cache_clear()
                    for k in ("FINDOC_EMBEDDING", "FINDOC_RERANKER"):
                        os.environ.pop(k, None)
                    if model:
                        os.environ["FINDOC_EMBEDDING"] = str(model)
                    if rerank:
                        os.environ["FINDOC_RERANKER"] = str(reranker)
                    name = (Path(model).name if model else "bm25") + (
                        "-reranked" if rerank else ""
                    )
                    reports[name] = evaluate(qfile, out / (name + ".json"))
            dump(
                out / "comparison.json",
                dict(
                    dataset_sha256=sha,
                    documents=len(docs),
                    questions=len(questions),
                    metrics=reports,
                ),
            )
        finally:
            encoder.cache_clear()
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return reports
