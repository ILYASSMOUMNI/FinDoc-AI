"""Reduce the private Drive extracts in .runtime/jury to anonymous notebook inputs.
Run from the project root with python -m tools.jury_stats.
"""

import json
from pathlib import Path
from collections import Counter, defaultdict
from research.evaluate import equal, score, key

ROOT = Path(".runtime/jury")
OUT = Path("reports/soutenance/mesures.json")


def read(k):
    return json.loads((ROOT / (k + ".json")).read_text("utf8"))


def reduce_fields(refs, preds):
    # Keep all five outcomes. A wrong value is both FP and FN for exact match.
    stats = defaultdict(lambda: defaultdict(lambda: [0] * 5))
    for r in refs:
        p = preds[key(r)]["fields"]
        for f in r["supervised_fields"]:
            a, b = r["fields"].get(f), p.get(f)
            if a in ("", None):
                i = int(b not in ("", None))
            elif b in ("", None):
                i = 2
            else:
                i = 4 if equal(f, a, b) else 3
            for dim, name in (
                ("field", f),
                ("source", r["source"]),
                ("quality", r.get("degradation") or "cord"),
            ):
                stats[dim][name][i] += 1
    return stats


def main():
    meta = read("meta")
    pages = read("refs")
    val = [r for r in pages if r["split"] == "validation"]
    test = [r for r in pages if r["split"] == "test"]
    for r, mask in zip(test, read("test_mask"), strict=True):
        r["supervised_fields"] = mask
    assert len(val) == len(test) == 230 and len(pages) == 1778
    assert meta["comp"]["manifest_sha256"] == meta["prov"]["manifest_sha256"]
    out = dict(
        ids=meta["ids"],
        counts=meta["prov"]["counts"],
        manifest=meta["prov"]["manifest_sha256"],
        languages=Counter(r["language"] for r in val),
        quality=Counter(r.get("degradation") or "cord" for r in val),
        history={},
        extraction={},
        anomalies={},
    )
    for k in ("base", "large", "donut", "anom"):
        out["history"][k] = [
            [r["epoch"], r.get("loss"), r.get("eval_loss", r.get("val_loss"))]
            for r in meta[k]
            if "loss" in r or "eval_loss" in r
        ]
    for k in (
        "tesseract",
        "academic",
        "paddle",
        "base",
        "large",
        "donut",
        "structure",
        "vlm",
        "local",
    ):
        if k == "local":
            pred = [
                json.loads(p.read_text("utf8"))
                for p in Path(".runtime/local-test").glob("prediction-*.json")
            ]
            ref = test
            expected = json.loads(Path("reports/local-test/metrics.json").read_text())[
                "all"
            ]
        else:
            ref = val
            pred = read(k)
            name = {
                "base": "layout-base-mixed",
                "large": "layout-large-mixed",
                "donut": "donut-mixed",
            }.get(k, k)
            expected = meta["comp"]["models"].get(name)
        by_key = {key(p): p for p in pred}
        assert len(pred) == len(by_key) == 230 and set(by_key) == set(map(key, ref))
        m, _ = score(ref, by_key)
        if expected:
            for metric in (
                "precision",
                "recall",
                "f1",
                "numeric_accuracy",
                "document_accuracy",
            ):
                assert abs(m[metric] - expected[metric]) < 1e-8, (k, metric)
        else:
            original = meta["vl"]["vlm"] if k == "vlm" else meta["structure"]
            assert abs(m["numeric_accuracy"] - original["numeric_accuracy"]) < 1e-8
        out["extraction"][k] = dict(
            **reduce_fields(ref, by_key),
            metrics={
                s: m[s]
                for s in (
                    "f1",
                    "precision",
                    "recall",
                    "numeric_accuracy",
                    "p50_ms",
                    "document_accuracy",
                    "pages",
                    "documents",
                )
            },
        )
    for k, t in meta["thresholds"].items():
        a = meta["apred"]
        out["anomalies"][k] = dict(
            threshold=t,
            points=[[r["anomaly"], r["scores"][k]] for r in a],
            metrics=meta["amet"]["validation"][k],
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf8")


if __name__ == "__main__":
    main()
