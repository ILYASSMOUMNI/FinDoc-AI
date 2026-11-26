"""Import released receipt/form annotations into the FinDoc page schema.

Only the explicitly selected CORD download uses the network. Local sources must
already be extracted. See docs/DATASETS.md for licenses, masks, and layouts.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unicodedata

from PIL import Image


CORD_REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"
CORD_CARD = "https://huggingface.co/datasets/naver-clova-ix/cord-v2"
SOURCES = {
    "cord": {
        "attribution": "Park et al., CORD, NAVER CLOVA, 2019; CORD v2, 2022",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "url": CORD_CARD,
        "revision": CORD_REVISION,
    },
    "sroie": {
        "attribution": "Huang et al., ICDAR2019 Competition on Scanned Receipt OCR and Information Extraction",
        "license": "User-supplied copy; consult the permission covering the supplied images and annotations",
        "url": "https://rrc.cvc.uab.es/?ch=13",
        "revision": "local",
    },
    "funsd": {
        "attribution": "Jaume, Ekenel and Thiran, FUNSD, ICDAR-OST 2019",
        "license": "EPFL FUNSD terms: non-commercial research and education; verify image rights",
        "license_url": "https://guillaumejaume.github.io/FUNSD/work/",
        "url": "https://guillaumejaume.github.io/FUNSD/",
        "revision": "local",
    },
}
SPLIT_PRIORITY = {"train": 0, "validation": 1, "test": 2}
CORD_FIELD = {
    "sub_total.subtotal_price": "subtotal",
    "sub_total.tax_price": "vat",
    "total.total_price": "total",
}


def _text(value):
    return " ".join(unicodedata.normalize("NFKC", str(value)).split())


def _fold(value):
    return re.sub(r"[^\w]+", "", _text(value).casefold())


def _box(coords, size):
    if len(coords) not in {4, 8} or not all(math.isfinite(float(c)) for c in coords):
        raise ValueError(f"Invalid coordinates: {coords!r}")
    x = [float(c) for c in coords[::2]]
    y = [float(c) for c in coords[1::2]]
    pixels = [min(x), min(y), max(x), max(y)]
    result = [max(0, min(1000, round(p * 1000 / s))) for p, s in zip(pixels, size * 2)]
    if result[0] >= result[2] or result[1] >= result[3]:
        raise ValueError(f"Empty or off-page normalized box {result!r}")
    return result


def _row(source, uid, split, language):
    if split not in SPLIT_PRIORITY or not re.fullmatch(r"[A-Za-z0-9_-]+", uid):
        raise ValueError(f"Invalid page identifier or split: {uid!r}, {split!r}")
    doc_id = f"{source}-{split}-{uid}"
    return {
        "doc_id": doc_id,
        "page": 1,
        "image": f"images/{doc_id}.png",
        "words": [],
        "boxes": [],
        "labels": [],
        "fields": {},
        "field_text": {},
        "source": source,
        "split": split,
        "original_split": split,
        "language": language,
        "supplier": "",
        "template": "",
        "group": doc_id,
        "reference_text": "",
        "supervised_fields": [],
        "span_fields": [],
        "tasks": [],
        "data_kind": "real",
        "reviewed_group": False,
        "quality_notes": [],
    }


def _cord_money(value):
    """Receipts use either grouping mark. Refuse ambiguous mixed notation."""
    raw = re.sub(r"^rp\.?\s*", "", value, flags=re.I).replace(" ", "")
    if re.fullmatch(r"\d+", raw):
        return str(int(raw))
    match = re.fullmatch(r"(\d{1,3})([.,])\d{3}(?:\2\d{3})*", raw)
    if match:
        return str(int(raw.replace(match[2], "")))
    if re.fullmatch(r"\d+[.,]\d{1,2}", raw):
        return format(Decimal(raw.replace(",", ".")), "f")
    match = re.fullmatch(r"(\d{1,3}(?:[.]\d{3})+),(\d{1,2})", raw)
    if match:
        return f"{int(match[1].replace('.', ''))}.{match[2]}"
    match = re.fullmatch(r"(\d{1,3}(?:[,]\d{3})+)\.(\d{1,2})", raw)
    if match:
        return f"{int(match[1].replace(',', ''))}.{match[2]}"
    raise ValueError(f"Ambiguous CORD amount: {value!r}")


def cord_page(ground_truth, size, split, uid):
    """Convert one official ground_truth object; preserve annotated-value spans."""
    gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    row = _row("cord", str(uid), split, "id")
    row.update(
        tasks=["kie", "ocr-regions"],
        reference_scope="annotated_regions",
        supervised_fields=sorted(CORD_FIELD.values()),
        box_granularity="word",
    )
    source_size = gt.get("meta", {}).get("image_size")
    if source_size and (source_size["width"], source_size["height"]) != tuple(size):
        raise ValueError(f"{row['doc_id']}: image does not match annotation dimensions")
    field_runs = defaultdict(list)
    grouped_words = defaultdict(list)
    for line in gt["valid_line"]:
        category = line["category"].replace("subtotal.", "sub_total.")
        field = CORD_FIELD.get(category)
        run = []
        for token in line["words"]:
            word = _text(token["text"])
            if not word:
                continue
            quad = token["quad"]
            coordinates = [quad[k] for i in range(1, 5) for k in (f"x{i}", f"y{i}")]
            box = _box(coordinates, size)
            index = len(row["words"])
            row["words"].append(word)
            row["boxes"].append(box)
            row["labels"].append("O")
            grouped_words[token["row_id"]].append((box[0], word))
            if field and token.get("is_key", 0) in (False, 0, "0"):
                run.append(index)
        if run:
            field_runs[field].append(run)
    row["reference_text"] = "\n".join(
        " ".join(word for _, word in sorted(grouped_words[k]))
        for k in sorted(grouped_words, key=int)
    )
    for category, field in CORD_FIELD.items():
        section, key = category.split(".")
        branch = gt["gt_parse"].get(
            section, gt["gt_parse"].get(section.replace("_", ""), {})
        )
        branches = branch if isinstance(branch, list) else [branch]
        values = [
            _text(b[key])
            for b in branches
            if isinstance(b, dict) and b.get(key) is not None
        ]
        if not values:
            continue
        if len(values) != 1:
            row["supervised_fields"].remove(field)
            row["quality_notes"].append(f"{field}: multiple values for a scalar field")
            continue
        try:
            row["fields"][field] = _cord_money(values[0])
        except ValueError:
            row["supervised_fields"].remove(field)
            row["quality_notes"].append(f"{field}: ambiguous number {values[0]!r}")
            continue
        row["field_text"][field] = values[0]
        matches = [
            run
            for run in field_runs[field]
            if _text("".join(row["words"][i] for i in run)).replace(" ", "").casefold()
            == values[0].replace(" ", "").casefold()
        ]
        if len(matches) == 1:
            for n, i in enumerate(matches[0]):
                row["labels"][i] = ("I-" if n else "B-") + field
            row["span_fields"].append(field)
        else:
            row["quality_notes"].append(f"{field}: no unique annotated span")
    return row


def sroie_page(transcript, entities, size, split, uid):
    row = _row("sroie", uid, split, "en")
    row.update(
        tasks=["ocr", "kie"],
        reference_scope="annotated_lines",
        box_granularity="line",
        supervised_fields=["supplier", "date", "total"],
    )
    lines = []
    for raw in transcript.splitlines():
        if not raw.strip():
            continue
        values = raw.split(",", 8)
        if len(values) != 9:
            raise ValueError(f"{uid}: expected 8 coordinates and transcript")
        line = _text(values[-1])
        box = _box(values[:8], size)
        lines.append(line)
        for word in line.split():
            row["words"].append(word)
            row["boxes"].append(box.copy())
            row["labels"].append("O")
    row["reference_text"] = "\n".join(lines)
    for key, field in [("company", "supplier"), ("date", "date"), ("total", "total")]:
        if not isinstance(entities.get(key), str) or not entities[key].strip():
            row["supervised_fields"].remove(field)
            continue
        target = _text(entities[key])
        row["fields"][field] = row["field_text"][field] = target
        if field == "total" and re.fullmatch(
            r"\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?", target
        ):
            row["fields"][field] = target.replace(",", "")
        gold = [_fold(t) for t in target.split()]
        words = [_fold(t) for t in row["words"]]
        spans = [
            i
            for i in range(len(words) - len(gold) + 1)
            if words[i : i + len(gold)] == gold
        ]
        if len(spans) == 1 and all(
            tag == "O" for tag in row["labels"][spans[0] : spans[0] + len(gold)]
        ):
            start = spans[0]
            row["labels"][start : start + len(gold)] = ["B-" + field] + [
                "I-" + field
            ] * (len(gold) - 1)
            row["span_fields"].append(field)
        else:
            row["quality_notes"].append(f"{field}: no unique transcript span")
    row["supplier"] = _fold(row["fields"].get("supplier", ""))
    return row


def funsd_page(annotation, size, split, uid):
    row = _row("funsd", uid, split, "en")
    row.update(tasks=["ocr"], reference_scope="annotated_words", box_granularity="word")
    lines = []
    for entity in annotation["form"]:
        line = []
        for token in entity["words"]:
            word = _text(token["text"])
            if word:
                row["words"].append(word)
                row["boxes"].append(_box(token["box"], size))
                row["labels"].append("O")
                line.append(word)
        if line:
            lines.append(" ".join(line))
    row["reference_text"] = "\n".join(lines)
    return row


def _image_for(directory, stem):
    found = [
        p
        for p in directory.glob(stem + ".*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    ]
    if len(found) != 1:
        raise ValueError(
            f"Expected one image for {directory / stem}, found {len(found)}"
        )
    return found[0]


def _local_pages(source, root):
    variants = {
        "train": ("train", "training_data"),
        "validation": ("validation", "dev"),
        "test": ("test", "testing_data"),
    }
    for split, names in variants.items():
        folders = [root / name for name in names if (root / name).is_dir()]
        if not folders:
            continue
        if len(folders) > 1:
            raise ValueError(f"Ambiguous {split} directories: {folders}")
        folder = folders[0]
        if source == "sroie":
            annotations = sorted((folder / "box").glob("*.txt"))
        else:
            annotations = sorted((folder / "annotations").glob("*.json"))
        if not annotations:
            raise ValueError(
                f"{folder}: expected {source} annotation files (see docs/DATASETS.md)"
            )
        for path in annotations:
            uid = path.stem
            image_dir = folder / ("img" if source == "sroie" else "images")
            with Image.open(_image_for(image_dir, uid)) as image:
                if source == "sroie":
                    ent_dir = folder / "entities"
                    candidates = [ent_dir / (uid + ext) for ext in (".json", ".txt")]
                    matches = [p for p in candidates if p.is_file()]
                    if len(matches) > 1:
                        raise ValueError(f"Multiple entity records for {uid}")
                    entities = (
                        json.loads(matches[0].read_text("utf-8-sig")) if matches else {}
                    )
                    row = sroie_page(
                        path.read_text("utf-8-sig"), entities, image.size, split, uid
                    )
                    if not matches:
                        row["tasks"] = ["ocr"]
                else:
                    annotation = json.loads(path.read_text("utf-8-sig"))
                    row = funsd_page(annotation, image.size, split, uid)
                yield row, image


def _cord_pages():
    from datasets import load_dataset

    dataset = load_dataset(
        "naver-clova-ix/cord-v2", revision=CORD_REVISION, streaming=True
    )
    for split in SPLIT_PRIORITY:
        for i, sample in enumerate(dataset[split]):
            image = sample["image"]
            yield cord_page(sample["ground_truth"], image.size, split, i), image


def _fingerprint(image):
    small = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = small.tobytes()
    bits = 0
    for j in range(8):
        for i in range(8):
            bits = (bits << 1) | (pixels[9 * j + i] < pixels[9 * j + i + 1])
    return bits


def _audit_groups(rows, groups):
    by_id = {r["doc_id"]: r for r in rows}
    unmatched = set(groups) - set(by_id)
    if unmatched:
        raise ValueError(f"Unknown document in groups CSV: {min(unmatched)}")
    if groups and set(groups) != set(by_id):
        raise ValueError("A reviewed group CSV must cover every imported document")
    parents = list(range(len(rows)))

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    first = {}
    signatures = []
    for i, row in enumerate(rows):
        if groups:
            meta = groups[row["doc_id"]]
            for key in ("supplier", "template"):
                if not meta[key].strip():
                    raise ValueError(f"Empty {key} in group CSV for {row['doc_id']}")
                row[key] = meta[key].strip()
            row["reviewed_group"] = True
        keys = [("exact", row["pixel_sha256"])]
        keys.extend((k, _fold(row[k])) for k in ("supplier", "template") if row[k])
        for key in keys:
            if key in first:
                parents[root(i)] = root(first[key])
            else:
                first[key] = i
        dhash, ratio = int(row["dhash"], 16), row["aspect_ratio"]
        for j, (prior_hash, prior_ratio) in enumerate(signatures):
            if (
                abs(math.log(ratio / prior_ratio)) < 0.04
                and (dhash ^ prior_hash).bit_count() <= 3
            ):
                parents[root(i)] = root(j)
        signatures.append((dhash, ratio))
    families = defaultdict(list)
    for i, row in enumerate(rows):
        families[root(i)].append(row)
    dropped = []
    retained = []
    for family in families.values():
        split = max((r["split"] for r in family), key=SPLIT_PRIORITY.get)
        group = min(r["doc_id"] for r in family)
        seen = set()
        for row in family:
            row["group"] = group
            if row["split"] != split or row["pixel_sha256"] in seen:
                dropped.append(row["doc_id"])
            else:
                seen.add(row["pixel_sha256"])
                retained.append(row)
    if not any(r["split"] == "validation" for r in retained):
        train_groups = sorted(
            {r["group"] for r in retained if r["split"] == "train"},
            key=lambda g: hashlib.sha256(g.encode()).hexdigest(),
        )
        if len(train_groups) >= 2:
            validation = set(train_groups[: max(1, round(len(train_groups) * 0.15))])
            for row in retained:
                if row["group"] in validation:
                    row["split"] = "validation"
    return retained, sorted(dropped)


def import_public(source, output, *, input_dir=None, download=False, groups_csv=None):
    """Atomically publish one new directory with pages.jsonl, images, and provenance."""
    if source not in SOURCES:
        raise ValueError(f"Unknown source: {source}")
    if source == "cord" and (not download or input_dir is not None):
        raise ValueError(
            "CORD import requires --download and uses the official pinned release"
        )
    if source != "cord" and (download or not input_dir or not Path(input_dir).is_dir()):
        raise ValueError("Supply an existing local --input directory for SROIE/FUNSD")
    groups = {}
    if groups_csv:
        with Path(groups_csv).open(encoding="utf-8-sig", newline="") as f:
            for record in csv.DictReader(f):
                uid = record["doc_id"]
                if uid in groups:
                    raise ValueError(f"Duplicate group record: {uid}")
                groups[uid] = record
        if not groups:
            raise ValueError("Group CSV is empty")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Choose a new dataset version directory: {output}")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "stage"
        (dest / "images").mkdir(parents=True)
        rows = []
        records = (
            _cord_pages() if source == "cord" else _local_pages(source, Path(input_dir))
        )
        for row, image in records:
            if not row["words"]:
                raise ValueError(f"Empty annotated page: {row['doc_id']}")
            rgb = image.convert("RGB")
            row["pixel_sha256"] = hashlib.sha256(
                str(rgb.size).encode() + rgb.tobytes()
            ).hexdigest()
            row["dhash"] = f"{_fingerprint(rgb):016x}"
            row["aspect_ratio"] = rgb.width / rgb.height
            rgb.save(dest / row["image"], compress_level=2)
            rows.append(row)
        if not rows:
            raise ValueError(
                "No annotated pages found; check source directory structure"
            )
        kept, dropped = _audit_groups(rows, groups)
        for uid in dropped:
            (dest / "images" / (uid + ".png")).unlink()
        manifest = dest / "pages.jsonl"
        with manifest.open("w", encoding="utf-8", newline="\n") as f:
            for row in kept:
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        provenance = {
            **SOURCES[source],
            "source": source,
            "schema_version": 1,
            "transformations": "Normalized coordinates, mapped labels, selected scalar fields, lossless PNG encoding, split leakage audit",
            "input_pages": len(rows),
            "output_pages": len(kept),
            "dropped_overlap_or_duplicate": dropped,
            "reviewed_supplier_template_groups": bool(groups),
            "split_counts": dict(Counter(r["split"] for r in kept)),
            "pages_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        }
        (dest / "provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )
        os.rename(dest, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=tuple(SOURCES))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--groups", type=Path)
    args = parser.parse_args()
    print(
        import_public(
            args.source,
            args.out,
            input_dir=args.input,
            download=args.download,
            groups_csv=args.groups,
        )
    )


if __name__ == "__main__":
    main()
