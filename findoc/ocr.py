"""OCR engines return word coordinates in the LayoutLM 0..1000 coordinate space."""

import csv
import io
import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image


@lru_cache(maxsize=1)
def executable():
    found = os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
    if not found and os.name == "nt":
        found = str(
            Path(os.environ.get("ProgramFiles", "C:/Program Files"))
            / "Tesseract-OCR/tesseract.exe"
        )
    if not found or not Path(found).is_file():
        raise RuntimeError("Installez Tesseract et configurez TESSERACT_CMD.")
    return found


def environment():
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    local = Path(".runtime/tessdata").resolve()
    if not env.get("TESSDATA_PREFIX") and (local / "languages.json").is_file():
        env["TESSDATA_PREFIX"] = str(local)
    return env


@lru_cache(maxsize=1)
def languages():
    output = subprocess.check_output(
        [executable(), "--list-langs"], timeout=15, env=environment()
    ).decode("utf8")
    return set(output.splitlines()[1:])


def run(image, args):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return subprocess.run(
        [executable(), "stdin", "stdout", *args],
        input=stream.getvalue(),
        capture_output=True,
        timeout=90,
        env=environment(),
    )


def orientation(image):
    if "osd" in languages():
        response = run(image, ["--psm", "0", "-l", "osd", "--dpi", "200"])
        match = re.search(rb"Rotate:\s*(\d+)", response.stdout)
        if match:
            return int(match[1])
    return None


def quality(image):
    import cv2

    gray = np.asarray(image.convert("L"))
    return {
        "contrast": float(gray.std()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
    }


def read_tesseract(image, language="eng"):
    aliases = {"fr": "fra", "ar": "ara", "en": "eng"}
    requested = [aliases.get(k, k) for k in language.split("+")]
    selected = [k for k in requested if k in languages()]
    if not selected:
        selected = (
            ["eng"] if "eng" in languages() else sorted(languages() - {"osd"})[:1]
        )
    if not selected:
        raise RuntimeError("Aucun modèle linguistique Tesseract installé")
    response = run(
        image,
        [
            "-l",
            "+".join(selected),
            "--psm",
            "6",
            "--dpi",
            "200",
            "-c",
            "tessedit_create_tsv=1",
        ],
    )
    if response.returncode:
        raise RuntimeError(response.stderr.decode("utf8", "replace")[-400:])
    words, boxes, scores, lines = [], [], [], {}
    for row in csv.DictReader(
        io.StringIO(response.stdout.decode("utf8", "replace")),
        delimiter="\t",
        quoting=csv.QUOTE_NONE,
    ):
        word = (row.get("text") or "").strip()
        if row["level"] != "5" or not word:
            continue
        x, y, w, h = (int(row[k]) for k in ("left", "top", "width", "height"))
        boxes.append(
            [
                max(0, min(1000, round(1000 * n / d)))
                for n, d in zip((x, y, x + w, y + h), image.size * 2)
            ]
        )
        words.append(word)
        scores.append(max(0, float(row["conf"])) / 100)
        key = tuple(row[k] for k in ("block_num", "par_num", "line_num"))
        lines.setdefault(key, []).append(word)
    return {
        "text": "\n".join(" ".join(line) for line in lines.values()),
        "words": words,
        "boxes": boxes,
        "scores": scores,
        "engine": "tesseract",
        "orientation": None,
        "languages": selected,
    }


@lru_cache(maxsize=1)
def _ppocr():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)


def read_ppocr(image):
    """Local PP-OCRv4 ONNX. Preserve separate word boxes for layout inference."""
    from findoc.statements import visual_rows

    detections, _ = _ppocr()(image, return_word_box=True)
    if not detections:
        raise ValueError("Aucun texte PP-OCR")
    words, boxes = [], []
    for polygon, text, *_ in detections:
        x, y = zip(*polygon)
        box = [
            round(1000 * value / dim)
            for value, dim in zip((min(x), min(y), max(x), max(y)), image.size * 2)
        ]
        words.append(text)
        boxes.append([min(1000, max(0, v)) for v in box])
    rows = visual_rows(words, boxes)
    transcript = "\n".join(" ".join(cell for cell, _ in row) for row in rows)
    tokens, regions, confidence = [], [], []
    for polygon, text, score, chars, letters, _ in detections:
        if "".join(letters) != text or len(chars) != len(text):
            chars = [polygon] * len(text)
        for match in re.finditer(r"[^\s:：]+|[:：]", text):
            x, y = zip(
                *(
                    point
                    for char in chars[match.start() : match.end()]
                    for point in char
                )
            )
            regions.append(
                [
                    min(1000, max(0, round(1000 * v / dim)))
                    for v, dim in zip((min(x), min(y), max(x), max(y)), image.size * 2)
                ]
            )
            tokens.append(match[0])
            confidence.append(float(score))
    return dict(
        text=transcript,
        words=tokens,
        boxes=regions,
        scores=confidence,
        engine="PP-OCRv4",
        orientation=None,
    )


def recognize(image, lang="fra+eng+ara", preprocess=True):
    import cv2

    angle = orientation(image)
    if angle:
        image = image.rotate(-angle, expand=True, fillcolor="white")
    stats = quality(image)
    best = read_tesseract(image, lang)
    if preprocess and stats["contrast"] < 55:
        gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
        candidate = read_tesseract(
            Image.fromarray(cv2.createCLAHE(2.0, (8, 8)).apply(gray)), lang
        )

        def score(result):
            return sum(c * len(w) for c, w in zip(result["scores"], result["words"]))

        if score(candidate) > score(best):
            best = candidate
            best["preprocessing"] = "clahe"
    best.update(orientation=angle, quality=stats)
    return image, best
