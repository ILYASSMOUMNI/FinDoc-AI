"""Measure the actual production router on the same annotated pages as single models."""

import argparse
import json
import os
from pathlib import Path
from research.data import rows, digest
from research.ocr_experiment import _PeakMemory
from findoc.pipeline import process


def benchmark(root, policy, mode, split, out):
    root = Path(root)
    sha = digest(root / "pages.jsonl")
    target = Path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".partial")
    with temp.open("w", encoding="utf8") as stream:
        for r in rows(root):
            if r["split"] != split:
                continue
            with _PeakMemory(
                "gpu:0" if os.getenv("FINDOC_DEVICE") == "cuda" else "cpu"
            ) as memory:
                prediction = process(root / r["image"], mode, policy)
            record = dict(
                doc_id=r["doc_id"],
                page=r["page"],
                split=split,
                manifest_sha256=sha,
                fields=prediction["fields"],
                engine="router-" + mode,
                text=prediction["pages"][0]["text"],
                sources=prediction["sources"],
                issues=prediction["issues"],
                latency_ms=prediction["timings"]["end_to_end_ms"],
                peak_ram_mb=memory.rss / 2**20,
                peak_vram_mb=memory.vram / 2**20 if memory.vram else None,
            )
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    temp.replace(target)
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "policy", "mode", "split", "out"):
        p.add_argument(k)
    a = vars(p.parse_args())
    a["policy"] = json.loads(Path(a["policy"]).read_text("utf8"))
    benchmark(**a)
