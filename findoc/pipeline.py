import os
import json
import threading
import time
from contextlib import closing
from pathlib import Path
from PIL import Image, ImageOps
from findoc import core
from findoc.invoice_completion import calculated_amount, reconcile_amounts, source_lines
from findoc.ocr import recognize
from findoc.statements import (
    StatementReader,
    pdf_words,
    statement_document,
    statement_issues,
)

PDF_LOCK = threading.RLock()
MAX_PIXELS = 20_000_000


def page_input(path):
    with path.open("rb") as stream:
        is_pdf = stream.read(5) == b"%PDF-"
    if not is_pdf:
        with Image.open(path) as original:
            if (
                original.format not in {"PNG", "JPEG", "WEBP", "TIFF"}
                or original.width * original.height > MAX_PIXELS
                or getattr(original, "n_frames", 1) > 1
            ):
                raise ValueError("Image non prise en charge ou trop grande")
            yield ImageOps.exif_transpose(original).convert("RGB"), None
        return
    import pypdfium2 as pdf

    with PDF_LOCK:
        document = pdf.PdfDocument(path)
    try:
        with PDF_LOCK:
            count = len(document)
        if count < 1 or count > 60:
            raise ValueError("PDF limité à 60 pages")
        statement_pages = False
        for i in range(count):
            with PDF_LOCK, closing(document[i]) as page:
                w, h = page.get_size()
                if min(w, h) <= 0:
                    raise ValueError("Dimensions PDF invalides")
                scale = min(2.1, 3500 / max(w, h))
                bmp = page.render(scale=scale)
                try:
                    image = bmp.to_pil().convert("RGB")
                finally:
                    bmp.close()
                tp = page.get_textpage()
                with closing(tp):
                    text = tp.get_text_bounded().strip()
                    native = None
                    if (
                        len(core.words(text)) >= 8
                        and sum(ch.isalnum() for ch in text) >= 25
                        and text.count("�") <= len(text) * 0.01
                    ):
                        statement_pages = statement_pages or statement_document(text)
                        words, boxes = (
                            pdf_words(tp, page.get_bbox())
                            if statement_pages
                            else ([], [])
                        )
                        native = {
                            "text": text,
                            "words": words,
                            "boxes": boxes,
                            "scores": [],
                            "engine": "pdf",
                            "orientation": page.get_rotation(),
                        }
            yield image, native
    finally:
        with PDF_LOCK:
            document.close()


def active_policy():
    from findoc.store import root

    path = os.getenv("FINDOC_POLICY")
    if path:
        return json.loads(Path(path).read_text("utf8"))
    installed = root() / "model-policy.json"
    return json.loads(installed.read_text("utf8")) if installed.exists() else {}


def calibrated(policy, engine, field, raw):
    rule = policy.get("calibration", {}).get(engine, {}).get(field)
    if not rule or raw is None or raw < rule["min_score"]:
        return None
    return rule["precision"]


def process(path, mode="balanced", policy=None, cache_identity=None):
    from findoc.models import infer

    t0 = time.perf_counter()
    policy = active_policy() if policy is None else policy
    fields = {}
    sources = {}
    pages = []
    notes = []
    statement_reader = StatementReader()
    tables = []
    times = {"ocr_ms": 0.0, "extraction_ms": 0.0}
    route = policy.get("modes", {}).get(mode, {})
    for number, (image, native) in enumerate(page_input(Path(path)), 1):
        models_run = []
        ts = time.perf_counter()
        page = native
        if page is None:
            if route.get("ocr") == "paddle":
                try:
                    from research.paddle_models import read_paddle

                    page = read_paddle(
                        image,
                        language=route.get("language", "fr"),
                        device=os.getenv("FINDOC_PADDLE_DEVICE", "cpu"),
                    )
                except (ImportError, RuntimeError, ValueError, OSError) as exc:
                    notes.append(
                        f"Page {number} · PaddleOCR indisponible ({type(exc).__name__})"
                    )
            if page is None:
                if cache_identity:
                    from findoc.store import cached_ocr

                    image, page = cached_ocr(
                        cache_identity, number, image, mode != "fast"
                    )
                else:
                    image, page = recognize(image, preprocess=mode != "fast")
        times["ocr_ms"] += (time.perf_counter() - ts) * 1000
        ts = time.perf_counter()
        page_tables = statement_reader.read(page, number)
        if page_tables or statement_document(page["text"]):
            tables.extend(page_tables)
            pages.append(
                {
                    **page,
                    "page": number,
                    "type": "statement",
                    "language": core.language(page["text"]),
                    "models_run": [],
                }
            )
            times["extraction_ms"] += (time.perf_counter() - ts) * 1000
            continue
        pred = core.extract_fields(page["text"])
        raw = (
            sum(page["scores"]) / len(page["scores"])
            if page.get("scores")
            else (1.0 if native else 0.0)
        )
        local = {
            k: (v, page["engine"], calibrated(policy, page["engine"], k, raw))
            for k, v in pred.items()
        }
        # Second stage is selective. Financial values generated without independent evidence require review.
        for slot in ("primary", "secondary"):
            spec = route.get(slot)
            if not spec or (
                slot == "secondary"
                and not core.validate(
                    {k: v[0] for k, v in local.items()}, check_completeness=True
                )
                and all(v[2] is not None for v in local.values())
            ):
                continue
            try:
                evidence = page
                if spec["kind"].startswith("layout") and not page["words"]:
                    image, evidence = recognize(image, preprocess=False)
                advanced = infer(spec["path"], spec["kind"], image, evidence)
                engine = spec.get("name", spec["kind"])
                models_run.append(engine)
                if not advanced["valid_json"]:
                    notes.append(f"Page {number} · génération JSON invalide")
                for k, v in advanced["fields"].items():
                    conf = calibrated(policy, engine, k, advanced["scores"].get(k))
                    old = local.get(k)
                    if old and old[0] != v:
                        notes.append(f"Page {number} · désaccord sur {k}")
                    if (
                        spec["kind"] == "donut"
                        and k in core.NUMERIC
                        and pred.get(k) != v
                    ):
                        notes.append(
                            f"Page {number} · {k} généré sans confirmation OCR"
                        )
                        continue
                    if not old or (
                        conf is not None and (old[2] is None or conf > old[2])
                    ):
                        local[k] = (v, engine, conf)
            except (ImportError, RuntimeError, OSError, ValueError) as exc:
                notes.append(
                    f"Page {number} · modèle indisponible ({type(exc).__name__})"
                )
        for k, (v, engine, conf) in local.items():
            if k in fields and fields[k] != v:
                notes.append(f"Page {number} · valeurs concurrentes pour {k}")
                continue
            fields[k] = v
            sources[k] = dict(page=number, engine=engine, confidence=conf)
        pages.append(
            {
                **page,
                "page": number,
                "models_run": models_run,
                "type": core.classify(page["text"]),
                "language": core.language(page["text"]),
            }
        )
        times["extraction_ms"] += (time.perf_counter() - ts) * 1000
    times["end_to_end_ms"] = (time.perf_counter() - t0) * 1000
    if statement_reader.detected:
        issues = [issue for table in tables for issue in table["issues"]]
        issues += statement_issues(tables)
        if not tables:
            issues.append("État financier détecté. Aucune ligne de tableau lisible.")
        return dict(
            kind="financial_statement",
            tables=tables,
            fields={},
            sources={},
            pages=pages,
            issues=list(dict.fromkeys(issues)),
            timings=times,
        )
    if any(s["confidence"] is None for s in sources.values()):
        notes.append("Confiance non étalonnée · vérification humaine requise")
    amounts, _ = reconcile_amounts(fields, pages, source_lines(pages))
    if not amounts and any(page["type"] == "invoice" for page in pages):
        amounts = calculated_amount(fields)
    for field, suggestion in amounts.items():
        fields[field] = suggestion["value"]
        sources[field] = {
            "engine": "Calcul local",
            **{k: v for k, v in suggestion.items() if k != "value"},
        }
    return dict(
        fields=fields,
        sources=sources,
        pages=pages,
        issues=list(dict.fromkeys(core.validate(fields) + notes)),
        timings=times,
    )
