"""Paired, page-level OCR benchmarks on the unified financial schema."""

import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import statistics
import threading
import time
import unicodedata

from findoc.core import NUMERIC, canonical, extract_fields, validate


ENGINES = ("tesseract", "academic", "paddle", "structure", "vlm")
TESS_LANGS = {"en": "eng", "fr": "fra", "ar": "ara", "id": "ind", "ms": "msa"}


def _distance(reference, predicted):
    try:
        from rapidfuzz.distance import Levenshtein
    except ImportError:
        # Two-row Wagner–Fischer fallback for a dependency-light CPU installation.
        if len(predicted) > len(reference):
            reference, predicted = predicted, reference
        previous = list(range(len(predicted) + 1))
        for i, expected in enumerate(reference, 1):
            row = [i]
            for j, actual in enumerate(predicted, 1):
                row.append(
                    min(
                        row[-1] + 1,
                        previous[j] + 1,
                        previous[j - 1] + (expected != actual),
                    )
                )
            previous = row
        return previous[-1]
    return Levenshtein.distance(reference, predicted)


def _text(value):
    return " ".join(unicodedata.normalize("NFC", value).split())


def _field_equal(key, expected, actual):
    if actual is None:
        return False
    try:
        return canonical(key, expected) == canonical(key, actual)
    except ValueError:
        return False


class _PeakMemory:
    """Sample process-tree RSS, including the Tesseract subprocess, and process VRAM."""

    def __init__(self, device):
        import psutil

        self.psutil = psutil
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.rss = 0
        self.vram = None
        self.nvml = None
        if device.startswith("gpu"):
            try:
                import pynvml

                pynvml.nvmlInit()
                self.nvml = pynvml
                self.handles = [
                    pynvml.nvmlDeviceGetHandleByIndex(i)
                    for i in range(pynvml.nvmlDeviceGetCount())
                ]
            except ImportError:
                pass
            except pynvml.NVMLError:
                self.nvml = None

    def sample(self):
        rss = 0
        pids = set()
        for proc in [self.process, *self.process.children(recursive=True)]:
            try:
                rss += proc.memory_info().rss
                pids.add(proc.pid)
            except (self.psutil.NoSuchProcess, self.psutil.AccessDenied):
                continue
        self.rss = max(self.rss, rss)
        if self.nvml:
            try:
                values = [
                    p.usedGpuMemory
                    for h in self.handles
                    for p in self.nvml.nvmlDeviceGetComputeRunningProcesses(h)
                    if p.pid in pids
                ]
                if values and all(
                    isinstance(v, int) and 0 <= v < 2**63 for v in values
                ):
                    self.vram = max(self.vram or 0, sum(values))
            except self.nvml.NVMLError:
                pass

    def poll(self):
        while not self.stop.wait(0.04):
            self.sample()

    def __enter__(self):
        self.sample()
        self.worker = threading.Thread(target=self.poll, daemon=True)
        self.worker.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.worker.join()
        self.sample()
        if self.nvml:
            self.nvml.nvmlShutdown()


def _predict(engine, image, language, device):
    if engine in ("academic", "tesseract"):
        from findoc.ocr import languages, read_tesseract, recognize

        requested = TESS_LANGS.get(language, language)
        missing = sorted(set(requested.split("+")) - languages())
        if missing:
            raise RuntimeError(
                f"Missing Tesseract language data for this comparison: {', '.join(missing)}"
            )
        if engine == "academic":
            return recognize(image, lang=requested, preprocess=True)[1]
        return read_tesseract(image, language=requested)
    from research.paddle_models import read_paddle, read_structure, read_vlm

    reader = {"paddle": read_paddle, "structure": read_structure, "vlm": read_vlm}[
        engine
    ]
    return reader(image, language=language, device=device)


def _measure(row, image_path, engine, device):
    from PIL import Image
    import psutil

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    with (
        image,
        _PeakMemory(
            device if engine not in ("academic", "tesseract") else "cpu"
        ) as memory,
    ):
        started = time.perf_counter()
        page = _predict(engine, image, row["language"], device)
        after_ocr = time.perf_counter()
        fields = extract_fields(page["text"])
        after_fields = time.perf_counter()
    reference, actual = _text(row["reference_text"]), _text(page["text"])
    expected_fields = {k: v for k, v in row["fields"].items() if v not in (None, "")}
    correct = {
        k: _field_equal(k, value, fields.get(k)) for k, value in expected_fields.items()
    }
    values = dict(
        doc_id=row["doc_id"],
        page=row["page"],
        source=row["source"],
        language=row["language"],
        split=row["split"],
        template=row.get("template"),
        degradation=row.get("degradation"),
        fields=fields,
        text=page["text"],
        engine=engine,
        orientation=page.get("orientation"),
        validation_issues=validate(fields),
        ocr_ms=(after_ocr - started) * 1000,
        field_ms=(after_fields - after_ocr) * 1000,
        latency_ms=(after_fields - started) * 1000,
        peak_ram_mb=memory.rss / (1024**2),
        peak_vram_mb=None if memory.vram is None else memory.vram / (1024**2),
        logical_cpus=psutil.cpu_count(),
        char_edits=_distance(reference, actual),
        chars=len(reference),
        word_edits=_distance(reference.split(), actual.split()),
        word_count=len(reference.split()),
        field_matches=correct,
    )
    for key in (
        "words",
        "boxes",
        "scores",
        "languages",
        "confidence_level",
        "geometry_levels",
        "blocks",
        "tables",
        "table_cells",
    ):
        if key in page:
            values[key] = page[key]
    return values


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _metrics(rows):
    from numpy import percentile

    expected = [(key, value) for r in rows for key, value in r["field_matches"].items()]
    numeric = [match for key, match in expected if key in NUMERIC]
    latencies = [r["latency_ms"] for r in rows]
    vrams = [r["peak_vram_mb"] for r in rows if r["peak_vram_mb"] is not None]
    return {
        "pages": len(rows),
        "cer": _ratio(
            sum(r["char_edits"] for r in rows), sum(r["chars"] for r in rows)
        ),
        "wer": _ratio(
            sum(r["word_edits"] for r in rows), sum(r["word_count"] for r in rows)
        ),
        "annotated_fields": len(expected),
        "field_exact_match": _ratio(sum(match for _, match in expected), len(expected)),
        "per_field": {
            name: {"count": len(matches), "accuracy": statistics.mean(matches)}
            for name in sorted({key for key, _ in expected})
            if (matches := [match for key, match in expected if key == name])
        },
        "numeric_accuracy": _ratio(sum(numeric), len(numeric)),
        "p50_ms": statistics.median(latencies),
        "p95_ms": float(percentile(latencies, 95)),
        "peak_ram_mb": max(r["peak_ram_mb"] for r in rows),
        "peak_vram_mb": max(vrams, default=None),
    }


def _dataset_rows(manifest, split, limit, root):
    if split not in {"validation", "test"}:
        raise ValueError(
            "Choose validation for development or test for the final comparison."
        )
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    rows, keys = [], set()
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["split"] != split:
                continue
            key = row["doc_id"], row["page"]
            if key in keys:
                raise ValueError(f"Duplicate document page {key}")
            keys.add(key)
            path = (root / row["image"]).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"Missing or out-of-dataset image at {key}")
            needed = (
                "doc_id",
                "page",
                "language",
                "split",
                "source",
                "fields",
                "reference_text",
            )
            sample = {name: row[name] for name in needed}
            sample.update(
                template=row.get("template"), degradation=row.get("degradation")
            )
            rows.append((sample, path))
            if limit and len(rows) == limit:
                break
    if not rows:
        raise ValueError(f"No {split} pages found in {manifest}")
    return rows


def _file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prediction_summary(prediction):
    return {
        k: prediction[k]
        for k in (
            "char_edits",
            "chars",
            "word_edits",
            "word_count",
            "field_matches",
            "latency_ms",
            "source",
            "language",
            "peak_ram_mb",
            "peak_vram_mb",
        )
    }


def _resume_partial(path, rows, identity):
    summaries = []
    if not path.is_file():
        return summaries
    valid_end = 0
    with path.open("rb+") as stream:
        for row, _ in rows:
            line = stream.readline()
            if not line.endswith(b"\n"):
                break
            try:
                prediction = json.loads(line)
                if (
                    prediction.get("resume_identity") != identity
                    or prediction["doc_id"] != row["doc_id"]
                    or prediction["page"] != row["page"]
                ):
                    break
                summaries.append(_prediction_summary(prediction))
            except (ValueError, KeyError, TypeError, AttributeError):
                break
            valid_end = stream.tell()
        stream.truncate(valid_end)
    return summaries


def benchmark(
    manifest,
    output_dir,
    engines=("tesseract", "paddle"),
    split="validation",
    device="cpu",
    limit=None,
    dataset_root=None,
):
    """Score the same pages for each engine, writing predictions and metrics atomically."""
    manifest = Path(manifest).resolve()
    root = Path(dataset_root or manifest.parent).resolve()
    if not engines or any(engine not in ENGINES for engine in engines):
        raise ValueError(f"Select at least one benchmark engine from {ENGINES}")
    rows = _dataset_rows(manifest, split, limit, root)
    # Group languages so a one-model RAM cache is sufficient. Preserve the
    # exact page selection and ordering across all contenders.
    rows.sort(
        key=lambda entry: (entry[0]["language"], entry[0]["doc_id"], entry[0]["page"])
    )
    digest = _file_hash(manifest)
    metrics_by_engine = {}
    for engine in engines:
        from research.paddle_models import clear_model_cache

        clear_model_cache()
        directory = Path(output_dir) / engine
        directory.mkdir(parents=True, exist_ok=True)
        out = directory / f"{split}.jsonl"
        temporary = out.with_suffix(".partial.jsonl")
        version_info = {}
        for package in (
            "paddleocr",
            "paddlex",
            "paddlepaddle",
            "paddlepaddle-gpu",
            "Pillow",
            "numpy",
            "sentencepiece",
            "protobuf",
            "rapidfuzz",
        ):
            try:
                version_info[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                pass
        if engine in ("academic", "tesseract"):
            import subprocess
            from findoc.ocr import executable

            output = subprocess.check_output([executable(), "--version"], timeout=10)
            version_info["tesseract"] = output.decode("utf-8", "replace").splitlines()[
                0
            ]
        engine_device = "cpu" if engine in ("academic", "tesseract") else device
        identity = dict(
            manifest=digest,
            engine=engine,
            device=engine_device,
            split=split,
            limit=limit,
            versions=version_info,
            schema=1,
        )
        summaries = _resume_partial(temporary, rows, identity)
        if summaries:
            print(
                f"{engine}: reprise de {len(summaries)}/{len(rows)} pages", flush=True
            )
        with temporary.open("a", encoding="utf-8") as stream:
            for index, (row, image_path) in enumerate(
                rows[len(summaries) :], len(summaries)
            ):
                try:
                    prediction = _measure(row, image_path, engine, device)
                except Exception as exc:
                    raise RuntimeError(
                        f"{engine}/{split}: page {index + 1}/{len(rows)}, "
                        f"document {row['doc_id']} page {row['page']} ({row['language']})"
                    ) from exc
                prediction["manifest_sha256"] = digest
                prediction["resume_identity"] = identity
                stream.write(
                    json.dumps(prediction, ensure_ascii=False, allow_nan=False) + "\n"
                )
                # Keep long page text, polygons and table markup on disk.
                summaries.append(_prediction_summary(prediction))
                stream.flush()
                if (index + 1) % 25 == 0:
                    print(f"{engine}: {index + 1}/{len(rows)} pages", flush=True)
        report = _metrics(summaries)
        for group in ("source", "language"):
            report["by_" + group] = {
                value: _metrics([r for r in summaries if r[group] == value])
                for value in sorted({r[group] for r in summaries})
            }
        report.update(
            manifest_sha256=digest,
            predictions_sha256=_file_hash(temporary),
            versions=version_info,
            engine=engine,
            device=engine_device,
            split=split,
            first_page_ms=summaries[0]["latency_ms"],
        )
        report_file = directory / f"{split}.metrics.json"
        temp_report = directory / f"{split}.partial.metrics.json"
        temp_report.write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(out)
        temp_report.replace(report_file)
        metrics_by_engine[engine] = report
    return metrics_by_engine


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--engines", nargs="+", choices=ENGINES, default=["tesseract", "paddle"]
    )
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dataset-root", type=Path)
    print(
        json.dumps(benchmark(**vars(parser.parse_args())), ensure_ascii=False, indent=2)
    )
