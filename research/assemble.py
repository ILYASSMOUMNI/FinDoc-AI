"""Assemble local financial page datasets, audit split leakage, and materialize cohorts."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import unicodedata

from PIL import Image

from research.data import assert_alignment, digest, rows


PRIORITY = {"train": 0, "validation": 1, "test": 2}
# A 256-bit gradient hash, sampled in portrait orientation. These settings
# control review workload; no distance is interpreted as proof of identity.
RADIUS = 4
NODE_BUDGET = 2048
PAIR_BUDGET = 256


def _norm(value):
    value = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return re.sub(r"[\W_]+", "", value, flags=re.UNICODE)


def _usable(value):
    value = _norm(value)
    return (
        value if value not in {"unknown", "unresolved", "none", "na", "inconnu"} else ""
    )


class Families:
    def __init__(self):
        self.parents = []
        self.sizes = []
        self.first = {}

    def add(self):
        i = len(self.parents)
        self.parents.append(i)
        self.sizes.append(1)
        return i

    def root(self, i):
        while i != self.parents[i]:
            self.parents[i] = self.parents[self.parents[i]]
            i = self.parents[i]
        return i

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a == b:
            return
        if self.sizes[a] < self.sizes[b]:
            a, b = b, a
        self.parents[b] = a
        self.sizes[a] += self.sizes[b]

    def tag(self, i, tag):
        self.join(i, self.first.setdefault(tag, i))


class HammingIndex:
    """Bounded BK-tree search; an incomplete search is explicitly quarantined."""

    def __init__(self):
        self.children = {}
        self.members = defaultdict(list)
        self.head = None

    def add(self, key, page_index):
        self.members[key].append(page_index)
        if key in self.children:
            return
        self.children[key] = {}
        if self.head is None:
            self.head = key
            return
        node = self.head
        while True:
            d = (key ^ node).bit_count()
            child = self.children[node].setdefault(d, key)
            if child == key:
                return
            node = child

    def candidates(self, key):
        stack = [] if self.head is None else [self.head]
        visited = 0
        while stack:
            node = stack.pop()
            visited += 1
            if visited > NODE_BUDGET:
                raise OverflowError("index_node_budget")
            distance = (key ^ node).bit_count()
            if distance <= RADIUS:
                for i in self.members[node]:
                    yield distance, i
            stack.extend(
                child
                for edge, child in self.children[node].items()
                if abs(edge - distance) <= RADIUS
            )


@dataclass(slots=True)
class Page:
    uid: str
    doc: str
    split: str
    source: str
    path: Path
    sha: str
    pixels: str
    visual: int
    shape: float
    ext: str
    synthetic: bool


def _fingerprints(path):
    sha = digest(path)
    with Image.open(path) as original:
        ext = {
            "JPEG": "jpg",
            "PNG": "png",
            "TIFF": "tif",
            "WEBP": "webp",
            "BMP": "bmp",
        }.get(original.format)
        if not ext:
            raise ValueError(f"Unsupported page image format at {path}")
        image = original.convert("RGB")
    height, width = image.height, image.width
    h = hashlib.sha256(str(image.size).encode())
    h.update(image.tobytes())
    if width > height:
        image = image.transpose(Image.Transpose.ROTATE_90)
    small = image.convert("L").resize((17, 16), Image.Resampling.LANCZOS).tobytes()
    bits = 0
    for y in range(16):
        for x in range(16):
            i = 17 * y + x
            bits = (bits << 1) | (small[i] < small[i + 1])
    return sha, h.hexdigest(), bits, max(width, height) / min(width, height), ext


def _read_decisions(path):
    decisions = {}
    if path is not None:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                decision = row["decision"].strip()
                if not decision or decision == "pending":
                    continue
                if decision not in {"distinct", "same_original"}:
                    raise ValueError(f"Unknown review decision: {decision}")
                key = tuple(sorted((row["page_a"], row["page_b"])))
                if key in decisions:
                    raise ValueError(f"Duplicate decision: {key}")
                decisions[key] = decision
    return decisions


def _collect(inputs, families):
    pages = []
    manifests = []
    key_labels = {}
    for root in inputs:
        version = digest(root / "pages.jsonl")
        manifests.append(version)
        for row in rows(root):
            assert_alignment(row)
            doc, p, source, split = (
                row["doc_id"],
                row["page"],
                row["source"],
                row["split"],
            )
            if (
                not doc
                or not source
                or not isinstance(p, int)
                or p < 1
                or split not in PRIORITY
            ):
                raise ValueError(f"Invalid identity/split in {root}")
            path = (root / row["image"]).resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError(f"Image outside dataset: {path}")
            sha, pixels, visual, shape, ext = _fingerprints(path)
            identity = (doc, p)
            label_hash = hashlib.sha256(
                json.dumps(
                    {k: row[k] for k in ("fields", "words", "boxes", "labels")},
                    sort_keys=True,
                    ensure_ascii=False,
                ).encode()
            ).hexdigest()
            if key_labels.setdefault(identity, (pixels, label_hash)) != (
                pixels,
                label_hash,
            ):
                raise ValueError(
                    f"Conflicting page identity/annotation {identity}; version or reconcile the imports"
                )
            uid = f"{doc}@{p}-{sha[:16]}"
            page = Page(
                uid,
                doc,
                split,
                source,
                path,
                sha,
                pixels,
                visual,
                shape,
                ext,
                row.get("data_kind") == "synthetic" or source == "synthetic-ma",
            )
            i = families.add()
            pages.append(page)
            families.tag(i, ("pixels", pixels))
            families.tag(i, ("doc", doc))
            for name in (
                "origin_doc_id",
                "parent_doc_id",
                "original_doc_id",
                "augmentation_of",
                "original_id",
                "parent_id",
            ):
                if row.get(name):
                    families.tag(i, ("doc", str(row[name])))
            for name in ("supplier", "template"):
                key = _usable(row.get(name))
                if key:
                    families.tag(i, (name, key))
            if _usable(row.get("group")):
                families.tag(i, ("source_group", source, str(row["group"])))
    if not pages:
        raise ValueError("Empty input manifests")
    return pages, manifests


def _review(pages, families, decisions, path):
    # A page is compared only against original higher-priority partitions.
    index = HammingIndex()
    pending = {}
    observed = set()
    counts = Counter()
    with path.open("w", encoding="utf-8", newline="") as stream:
        fields = [
            "page_a",
            "page_b",
            "path_a",
            "path_b",
            "distance",
            "decision",
            "reason",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for split in ("test", "validation", "train"):
            selected = [i for i, page in enumerate(pages) if page.split == split]
            for i in selected:
                page = pages[i]
                try:
                    for n, (distance, j) in enumerate(index.candidates(page.visual)):
                        if n >= PAIR_BUDGET:
                            raise OverflowError("candidate_pair_budget")
                        other = pages[j]
                        if (
                            families.root(i) == families.root(j)
                            or abs(math.log(page.shape / other.shape)) > 0.04
                        ):
                            continue
                        pair = tuple(sorted((page.uid, other.uid)))
                        observed.add(pair)
                        decision = decisions.get(pair, "pending")
                        counts[decision] += 1
                        writer.writerow(
                            dict(
                                page_a=page.uid,
                                page_b=other.uid,
                                path_a=str(page.path),
                                path_b=str(other.path),
                                distance=distance,
                                decision=decision,
                                reason="visual_candidate",
                            )
                        )
                        if decision == "same_original":
                            families.join(i, j)
                        elif decision == "pending":
                            pending[page.doc] = "pending_visual_review"
                except OverflowError as error:
                    pending[page.doc] = str(error)
                    counts[str(error)] += 1
                    writer.writerow(
                        dict(page_a=page.uid, path_a=str(page.path), reason=str(error))
                    )
            if split != "train":
                for i in selected:
                    index.add(pages[i].visual, i)
    # A reviewed transitive edge may be made redundant by an earlier confirmed
    # link, so allow unused decisions connecting pages already in the same family.
    id_index = {p.uid: i for i, p in enumerate(pages)}
    for pair in decisions.keys() - observed:
        if any(p not in id_index for p in pair) or families.root(
            id_index[pair[0]]
        ) != families.root(id_index[pair[1]]):
            raise ValueError(f"Review refers to a missing or changed candidate: {pair}")
    return pending, dict(counts)


def _emit(staging, inputs, manifests, pages, families, pending, regime):
    high = defaultdict(int)
    group_names = {}
    for i, page in enumerate(pages):
        group = families.root(i)
        high[group] = max(high[group], PRIORITY[page.split])
        group_names[group] = min(page.doc, group_names.get(group, page.doc))
    # Deduplicate equivalent documents. A repeated blank or cover page in a
    # different multi-page document remains part of that intact document.
    doc_fingerprints = defaultdict(list)
    for page in pages:
        doc_fingerprints[page.doc].append(page.pixels)
    document_hashes = {}
    duplicate_docs = set()
    for page in sorted(pages, key=lambda p: (-PRIORITY[p.split], p.doc)):
        if page.doc in pending:
            continue
        key = tuple(doc_fingerprints[page.doc])
        winner = document_hashes.setdefault(key, page.doc)
        if winner != page.doc:
            duplicate_docs.add(page.doc)
    (staging / "images").mkdir()
    counts, reasons = Counter(), Counter()
    summaries = defaultdict(set)
    written = set()
    from contextlib import ExitStack

    with ExitStack() as stack:
        names = (
            "pages",
            "pages.real-test",
            "train.real",
            "train.synthetic",
            "train.mixed",
        )
        streams = {
            name: stack.enter_context(
                (staging / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n")
            )
            for name in names
        }
        excluded = stack.enter_context(
            (staging / "exclusions.csv").open("w", encoding="utf-8", newline="")
        )
        writer = csv.writer(excluded)
        writer.writerow(["page", "split", "reason", "path"])
        i = 0
        for root, version in zip(inputs, manifests):
            if digest(root / "pages.jsonl") != version:
                raise RuntimeError(f"Manifest changed during assembly: {root}")
            for row in rows(root):
                page, group = pages[i], families.root(i)
                i += 1
                cohort = "synthetic" if page.synthetic else "real"
                identity = page.doc, row["page"]
                reason = ""
                if PRIORITY[page.split] < high[group]:
                    reason = "known_group_in_higher_priority_holdout"
                elif page.doc in pending:
                    reason = pending[page.doc]
                elif page.doc in duplicate_docs or identity in written:
                    reason = "exact_duplicate"
                elif page.split == "train" and regime not in ("mixed", cohort):
                    reason = "outside_training_regime"
                if reason:
                    reasons[reason] += 1
                    writer.writerow([page.uid, page.split, reason, str(page.path)])
                    continue
                target = staging / "images" / f"{page.sha}.{page.ext}"
                if not target.exists():
                    shutil.copyfile(page.path, target)
                    if digest(target) != page.sha:
                        raise RuntimeError(
                            f"Source image changed while copying: {page.path}"
                        )
                row.update(
                    image=target.relative_to(staging).as_posix(),
                    group=group_names[group],
                    data_kind=cohort,
                )
                line = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                streams["pages"].write(line)
                if page.split == "train":
                    streams[f"train.{cohort}"].write(line)
                    streams["train.mixed"].write(line)
                if page.split == "test" and cohort == "real":
                    streams["pages.real-test"].write(line)
                written.add(identity)
                key = f"{page.split}/{cohort}/{page.source}"
                counts[key] += 1
                summaries[key].add(page.doc)
    if not written:
        raise ValueError("Audit retained no pages")
    return {
        k: {"pages": n, "documents": len(summaries[k])}
        for k, n in sorted(counts.items())
    }, dict(reasons)


def assemble(output, inputs, *, decisions_csv=None, regime="mixed"):
    if regime not in {"real", "synthetic", "mixed"}:
        raise ValueError("Unknown training regime")
    roots = [Path(p).resolve(strict=True) for p in inputs]
    if not roots or len(set(roots)) != len(roots):
        raise ValueError("Provide one or more distinct dataset directories")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output version: {output}")
    if any(output.is_relative_to(root) for root in roots):
        raise ValueError("Place output outside the input directories")
    output.parent.mkdir(parents=True, exist_ok=True)
    families = Families()
    pages, manifests = _collect(roots, families)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "staging"
        staging.mkdir()
        pending, reviews = _review(
            pages, families, _read_decisions(decisions_csv), staging / "near-review.csv"
        )
        cohorts, exclusions = _emit(
            staging, roots, manifests, pages, families, pending, regime
        )
        sources = []
        for root, version in zip(roots, manifests):
            source = {"path": str(root), "manifest_sha256": version}
            for name in ("provenance.json", "config.json"):
                if (root / name).is_file():
                    source[name] = json.loads((root / name).read_text("utf-8"))
            sources.append(source)
        report = {
            "schema_version": 1,
            "regime": regime,
            "inputs": sources,
            "input_pages": len(pages),
            "counts": cohorts,
            "exclusions": exclusions,
            "visual_review": reviews,
            "decision_sha256": digest(decisions_csv) if decisions_csv else None,
            "near_match": {
                "dhash_bits": 256,
                "radius": RADIUS,
                "max_log_aspect_ratio_delta": 0.04,
                "node_budget": NODE_BUDGET,
                "pair_budget": PAIR_BUDGET,
            },
            "manifest_sha256": digest(staging / "pages.jsonl"),
            "real_test_sha256": digest(staging / "pages.real-test.jsonl"),
        }
        (staging / "provenance.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8"
        )
        os.rename(staging, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument(
        "--regime", choices=["mixed", "synthetic", "real"], default="mixed"
    )
    args = parser.parse_args()
    print(
        assemble(
            args.out, args.inputs, decisions_csv=args.decisions, regime=args.regime
        )
    )


if __name__ == "__main__":
    main()
