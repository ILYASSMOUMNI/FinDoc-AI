"""Build a local OCR research index. Keep raw public material outside training splits."""

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

from PIL import Image

from research.data import dump


def prepare(root):
    import pyarrow.parquet as pq

    source = root / "DATA_maroc.parquet"
    archive = root / "arabic-ocr-invoices-only.zip"
    index = root / "ocr-index.jsonl"
    patterns = {
        "subtotal": r"\b(?:total|montant)\s*h\.?t\b",
        "total": r"\b(?:total|montant)\s*t\.?t\.?c\b",
        "vat": r"\bt\.?v\.?a\b",
    }
    seen = set()
    counts = {"maroc": 0, "arabic": 0, "text_regions": 0}
    with index.with_suffix(".tmp").open("w", encoding="utf8") as output:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=4):
            for row in batch.to_pylist():
                data = row["image"]["bytes"]
                digest = hashlib.sha256(data).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                with Image.open(io.BytesIO(data)) as image:
                    size = image.size
                    image.verify()
                tokens = row["tokens"]
                labels = [
                    key
                    for key, pattern in patterns.items()
                    if any(re.search(pattern, token, re.I) for token in tokens)
                ]
                # No raw OCR, names, identifiers or amounts in this index.
                output.write(
                    json.dumps(
                        dict(
                            source="maroc",
                            sha256=digest,
                            size=size,
                            detected_labels=labels,
                            split="quarantine",
                        )
                    )
                    + "\n"
                )
                counts["maroc"] += 1
        with zipfile.ZipFile(archive) as bundle:
            images = {
                Path(name).stem: name
                for name in bundle.namelist()
                if name.startswith("img/")
            }
            for name in sorted(bundle.namelist()):
                if not name.startswith("ann/") or not name.endswith(".json"):
                    continue
                annotation = json.loads(bundle.read(name))
                path = images[Path(name).stem]
                data = bundle.read(path)
                digest = hashlib.sha256(data).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                with Image.open(io.BytesIO(data)) as image:
                    width, height = image.size
                    image.verify()
                regions = []
                for obj in annotation["objects"]:
                    if obj["classTitle"] not in {"Body text", "Title"}:
                        continue
                    x, y = zip(*obj["points"]["exterior"])
                    regions.append(
                        [
                            max(0, min(1000, round(1000 * v / d)))
                            for v, d in zip(
                                (min(x), min(y), max(x), max(y)),
                                (width, height, width, height),
                            )
                        ]
                    )
                counts["text_regions"] += len(regions)
                counts["arabic"] += 1
                output.write(
                    json.dumps(
                        dict(
                            source="arabic",
                            sha256=digest,
                            image=path,
                            boxes=regions,
                            size=[width, height],
                            split="ocr-review",
                        )
                    )
                    + "\n"
                )
    index.with_suffix(".tmp").replace(index)
    dump(root / "inventory.json", counts)
    print(counts)


if __name__ == "__main__":
    prepare(Path(".runtime/public-invoices"))
