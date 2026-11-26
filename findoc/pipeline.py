import os
import json
import threading
import time
from contextlib import closing
from pathlib import Path
from PIL import Image, ImageOps
from findoc import core
from findoc.ocr import recognize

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
                try:
                    text = tp.get_text_bounded().strip()
                finally:
                    tp.close()
                native = None
                if (
                    len(core.words(text)) >= 8
                    and sum(ch.isalnum() for ch in text) >= 25
                    and text.count("�") <= len(text) * 0.01
                ):
                    native = {
                        "text": text,
                        "words": [],
                        "boxes": [],
                        "scores": [],
                        "engine": "pdf",
                        "orientation": page.get_rotation(),
                    }
            yield image, native
    finally:
        with PDF_LOCK:
            document.close()


def active_policy():
    path = os.getenv("FINDOC_POLICY")
    return json.loads(Path(path).read_text("utf8")) if path else {}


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
    times = {"ocr_ms": 0.0, "extraction_ms": 0.0}
    route = policy.get("modes", {}).get(mode, {})
    for number, (image, native) in enumerate(page_input(Path(path)), 1):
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
                and not core.validate({k: v[0] for k, v in local.items()})
                and all(v[2] is not None for v in local.values())
            ):
                continue
            try:
                evidence = page
                if spec["kind"].startswith("layout") and not page["words"]:
                    image, evidence = recognize(image, preprocess=False)
                advanced = infer(spec["path"], spec["kind"], image, evidence)
                if not advanced["valid_json"]:
                    notes.append(f"Page {number} · génération JSON invalide")
                for k, v in advanced["fields"].items():
                    engine = spec.get("name", spec["kind"])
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
                "type": core.classify(page["text"]),
                "language": core.language(page["text"]),
            }
        )
        times["extraction_ms"] += (time.perf_counter() - ts) * 1000
    if any(s["confidence"] is None for s in sources.values()):
        notes.append("Confiance non étalonnée · vérification humaine requise")
    times["end_to_end_ms"] = (time.perf_counter() - t0) * 1000
    return dict(
        fields=fields,
        sources=sources,
        pages=pages,
        issues=list(dict.fromkeys(core.validate(fields) + notes)),
        timings=times,
    )
