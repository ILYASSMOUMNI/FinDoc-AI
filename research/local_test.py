"""Frozen CPU evaluation of the deployed high-precision pipeline, with resume."""

import io
import json
from pathlib import Path

from PIL import Image

from findoc.pipeline import active_policy, process
from research.data import digest, dump, rows
from research.evaluate import key, score
from research.public_data import CORD_REVISION, cord_page

ROOT = Path(".runtime")
SYN = ROOT / "assembled-500"
CORD = ROOT / "cord-test.parquet"
CACHE = ROOT / "local-test"
REPORT = Path("reports/local-test")
CORD_SHA = "51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7"


def cohort():
    import pyarrow.parquet as pq

    if digest(CORD) != CORD_SHA:
        raise ValueError("Version CORD incorrecte")
    all_rows = list(rows(SYN))
    other = {r["image"] for r in all_rows if r["split"] != "test"}
    samples = []
    for row in all_rows:
        if row["split"] != "test":
            continue
        path = SYN / row["image"]
        if row["image"] in other or digest(path) != path.stem:
            raise ValueError(path)
        samples.append((row, path, "synthetic"))
    if len(samples) != 130:
        raise ValueError("130 pages synthétiques attendues")
    for i, batch in enumerate(pq.ParquetFile(CORD).iter_batches(batch_size=1)):
        item = batch.to_pylist()[0]
        with Image.open(io.BytesIO(item["image"]["bytes"])) as im:
            row = cord_page(item["ground_truth"], im.size, "test", i)
            path = CACHE / f"cord-{i}.png"
            im.convert("RGB").save(path, compress_level=2)
        samples.append((row, path, "cord"))
    if len({key(r) for r, _, _ in samples}) != len(samples) or len(samples) != 230:
        raise ValueError("Partition de test incomplète ou doublons")
    return samples


def run():
    CACHE.mkdir(exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    policy = active_policy()
    model = policy["modes"]["high"]["secondary"]
    manifest = json.loads((ROOT / "colab-int8-source/manifest.json").read_text())
    sha = digest(Path(model["path"]) / "layout-int8.onnx")
    if sha != manifest["files"]["layout-int8.onnx"]:
        raise ValueError("Poids différents de l’export Colab")
    samples = cohort()
    protocol = dict(
        split="test",
        mode="high",
        model=model["name"],
        model_sha256=sha,
        cord_revision=CORD_REVISION,
        cord_sha256=CORD_SHA,
        local_synthetic_manifest=digest(SYN / "pages.jsonl"),
        code={p.name: digest(p) for p in Path("findoc").glob("*.py")},
        pages=[key(row) for row, _, _ in samples],
    )
    frozen = REPORT / "protocol.json"
    if frozen.exists() and json.loads(frozen.read_text()) != json.loads(
        json.dumps(protocol)
    ):
        raise ValueError("Le protocole a changé depuis le début du test")
    dump(frozen, protocol)
    predictions = {}
    for i, (row, path, _) in enumerate(samples, 1):
        dest = CACHE / f"prediction-{i}.json"
        if not dest.exists():
            result = process(path, "high", policy)
            page = result["pages"][0]
            if any("modèle indisponible" in msg for msg in result["issues"]):
                raise RuntimeError(result["issues"])
            prediction = dict(
                doc_id=row["doc_id"],
                page=row["page"],
                fields=result["fields"],
                engine=page["engine"],
                models=page["models_run"],
                latency_ms=result["timings"]["end_to_end_ms"],
            )
            dump(dest.with_suffix(".tmp"), prediction)
            dest.with_suffix(".tmp").replace(dest)
        pred = json.loads(dest.read_text("utf8"))
        if key(pred) != key(row):
            raise ValueError(dest)
        predictions[key(row)] = pred
        if i == 1 or i % 10 == 0:
            print(f"{i}/230", flush=True)
    report = {}
    for group in ("synthetic", "cord", "all"):
        refs = [r for r, _, g in samples if group in ("all", g)]
        metrics, errors = score(refs, predictions)
        metrics.update(
            pages=len(refs),
            documents=len({r["doc_id"] for r in refs}),
            layout_pages=sum(
                model["name"] in predictions[key(r)]["models"] for r in refs
            ),
        )
        report[group] = metrics
        dump(CACHE / f"{group}-errors.json", errors)
        print(group, metrics["f1"], metrics["numeric_accuracy"])
    dump(REPORT / "metrics.json", report)


if __name__ == "__main__":
    run()
