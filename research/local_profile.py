"""Profile a real English subset of synthetic validation via OCR and the local API."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import quote
import numpy as np
from research.data import rows, dump
from research.ocr_experiment import benchmark
from research.evaluate import score, load_lines, key


def run(root, out, n=12):
    root = Path(root).resolve()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    selected = [
        r for r in rows(root) if r["split"] == "validation" and r["language"] == "en"
    ][:n]
    manifest = out / "cohort.jsonl"
    with manifest.open("w", encoding="utf8") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = benchmark(manifest, out, engines=["tesseract"], dataset_root=root)[
        "tesseract"
    ]
    preds = load_lines(out / "tesseract" / "validation.jsonl")
    full, errors = score(selected, {key(p): p for p in preds})
    # Merge pages of one synthetic invoice into one image-PDF when profiling the upload API.
    groups = {}
    for r in selected:
        groups.setdefault(r["doc_id"], []).append(r)
    originals = {}
    from PIL import Image
    from io import BytesIO

    for doc in list(groups)[:3]:
        images = []
        for r in rows(root):
            if r["doc_id"] == doc:
                with Image.open(root / r["image"]) as im:
                    images.append(im.convert("RGB"))
        buf = BytesIO()
        images[0].save(buf, format="PDF", save_all=True, append_images=images[1:])
        originals[doc] = buf.getvalue()
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.Popen(
            [sys.executable, "-m", "findoc.server", "--port", "0"],
            env={**os.environ, "FINDOC_HOME": tmp},
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            url = proc.stdout.readline().strip().split()[-1]

            def api(route, data=None):
                req = Request(url + route, data=data)
                with urlopen(req, timeout=120) as res:
                    return json.load(res)

            lat = []
            document_ms = []
            ocr_ms = []
            extraction_ms = []
            start = time.perf_counter()
            for doc, blob in originals.items():
                t = time.perf_counter()
                uid = api(
                    "/api/documents?mode=balanced&name=" + quote(doc + ".pdf"), blob
                )["id"]
                lat.append((time.perf_counter() - t) * 1000)
                while time.perf_counter() - t < 180:
                    record = api(f"/api/documents/{uid}")
                    if record["status"] in ("review", "failed"):
                        break
                    time.sleep(0.1)
                if record["status"] != "review":
                    raise RuntimeError(record["error"] or record["status"])
                document_ms.append((time.perf_counter() - t) * 1000)
                timings = record["result"]["timings"]
                ocr_ms.append(timings["ocr_ms"])
                extraction_ms.append(timings["extraction_ms"])
            elapsed = time.perf_counter() - start
            queries = []
            for _ in range(25):
                t = time.perf_counter()
                api("/api/documents?limit=25")
                queries.append((time.perf_counter() - t) * 1000)
            os.environ["FINDOC_HOME"] = tmp
            from findoc.store import db

            with db() as c:
                q = []
                for _ in range(30):
                    t = time.perf_counter()
                    c.execute(
                        "SELECT id,status FROM documents ORDER BY id DESC LIMIT 25"
                    ).fetchall()
                    q.append((time.perf_counter() - t) * 1000)
            api_result = dict(
                documents=len(document_ms),
                documents_per_minute=len(document_ms) * 60 / elapsed,
                first_document_ms=document_ms[0],
                warm_median_ms=float(np.median(document_ms[1:]))
                if len(document_ms) > 1
                else None,
                p50_ms=float(np.median(document_ms)),
                p95_ms=float(np.percentile(document_ms, 95)),
                ocr_ms=ocr_ms,
                extraction_ms=extraction_ms,
                upload_response_ms=lat,
                list_api_p50_ms=float(np.median(queries)),
                database_p50_ms=float(np.median(q)),
            )
        finally:
            proc.terminate()
            proc.wait(timeout=15)
    result = dict(
        cohort="first English validation pages, synthetic-ma",
        pages=len(selected),
        ocr=report,
        fields=full,
        api=api_result,
        errors=errors[:15],
    )
    dump(out / "profile.json", result)
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            run(
                sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 12
            ),
            indent=2,
        )
    )
