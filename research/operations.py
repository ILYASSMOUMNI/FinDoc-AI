"""Aggregate inference telemetry and export reviewed annotations for supervised preparation."""

import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from findoc.store import db
from research.data import dump


def monitor(out, reference=None):
    lat = []
    confidence = []
    missing = Counter()
    docs = 0
    engines = Counter()
    with db() as c:
        states = dict(
            c.execute("SELECT status,COUNT(*) FROM documents GROUP BY status")
        )
        for row in c.execute("SELECT result FROM documents WHERE result IS NOT NULL"):
            d = json.loads(row[0])
            docs += 1
            lat.append(d["timings"]["end_to_end_ms"])
            for page in d["pages"]:
                engines[page["engine"]] += 1
            for source in d["sources"].values():
                if source.get("confidence") is not None:
                    confidence.append(source["confidence"])
            for issue in d.get("extraction_issues", d["issues"]):
                if issue.startswith("Champ manquant"):
                    missing[issue.split(" · ")[-1]] += 1
    histogram = np.histogram(confidence, bins=np.linspace(0, 1, 11))[0].tolist()
    report = dict(
        documents=docs,
        states=states,
        engines=dict(engines),
        missing=dict(missing),
        confidence_histogram=histogram,
        calibrated_fields=len(confidence),
        p50_ms=float(np.median(lat)) if lat else None,
        p95_ms=float(np.percentile(lat, 95)) if lat else None,
    )
    if reference and confidence:
        ref = json.loads(Path(reference).read_text("utf8"))["confidence_histogram"]
        if sum(ref):
            p = (np.array(ref) + 0.5) / (sum(ref) + 5)
            q = (np.array(histogram) + 0.5) / (sum(histogram) + 5)
            report["confidence_population_stability_index"] = float(
                sum((p - q) * np.log(p / q))
            )
    dump(out, report)


def export_annotations(out):
    with db() as c, Path(out).open("x", encoding="utf8") as f:
        for r in c.execute(
            "SELECT a.*, d.digest FROM annotations a JOIN documents d ON a.doc_id=d.id ORDER BY a.doc_id,a.version"
        ):
            f.write(
                json.dumps(
                    dict(
                        document_sha256=r["digest"],
                        document_id=r["doc_id"],
                        version=r["version"],
                        reviewed_at=r["created"],
                        fields=json.loads(r["fields"]),
                        prior_fields=json.loads(r["prior_fields"]),
                    ),
                    ensure_ascii=False,
                )
                + "\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["monitor", "export-annotations"])
    p.add_argument("out")
    p.add_argument("--reference")
    a = p.parse_args()
    if a.action == "monitor":
        monitor(a.out, a.reference)
    else:
        export_annotations(a.out)
