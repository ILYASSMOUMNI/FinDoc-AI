"""Paired CPU comparison of the four local invoice extraction routes."""

import argparse
from pathlib import Path

from findoc.pipeline import active_policy, process
from research.data import dump, rows
from research.evaluate import key, score


def compare_local(root, output, limit):
    policy = active_policy()
    spec = policy["modes"]["high"]["secondary"]
    routes = {
        "tesseract": {},
        "tesseract-layout": {"secondary": spec},
        "ppocr-v4": {"ocr": "ppocr-local"},
        "ppocr-v4-layout": {"ocr": "ppocr-local", "secondary": spec},
    }
    cohort = [
        row
        for row in rows(root)
        if row["split"] == "validation" and row["language"] == "en"
    ][:limit]
    if not cohort:
        raise ValueError("Aucune page de validation anglophone")
    report = {"pages": [key(row) for row in cohort], "models": {}}
    for name, route in routes.items():
        predictions = {}
        for row in cohort:
            result = process(
                root / row["image"], "balanced", {"modes": {"balanced": route}}
            )
            page = result["pages"][0]
            expected = "PP-OCRv4" if "ocr" in route else "tesseract"
            if page["engine"] != expected or (
                "secondary" in route and spec["name"] not in page["models_run"]
            ):
                raise RuntimeError(f"Chaîne incomplète · {name} · {result['issues']}")
            predictions[key(row)] = dict(
                fields=result["fields"], latency_ms=result["timings"]["end_to_end_ms"]
            )
        metrics, _ = score(cohort, predictions)
        report["models"][name] = metrics
        print(
            name,
            metrics["f1"],
            metrics["numeric_accuracy"],
            metrics["p50_ms"],
            flush=True,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    dump(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    compare_local(args.root, args.output, args.limit)
