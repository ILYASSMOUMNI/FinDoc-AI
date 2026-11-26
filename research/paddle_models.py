"""Lazy PaddleOCR 3.3.2 adapters. Importing this module does not load a model."""

from functools import lru_cache
from html.parser import HTMLParser
from importlib.metadata import version
import threading


LANGUAGES = {"fra": "fr", "eng": "en", "ara": "ar", "ind": "id", "msa": "ms"}
_LOCK = threading.RLock()


@lru_cache(maxsize=1)
def _pipeline(engine, language, device):
    if version("paddleocr") != "3.3.2":
        raise RuntimeError("Install the experiment's pinned paddleocr==3.3.2.")
    params = dict(
        device=device, use_doc_orientation_classify=True, use_doc_unwarping=False
    )
    if engine == "paddle":
        from paddleocr import PaddleOCR

        return PaddleOCR(
            lang=language,
            ocr_version="PP-OCRv5",
            use_textline_orientation=True,
            **params,
        )
    if engine == "structure":
        from paddleocr import PPStructureV3

        # The pinned Structure wrapper has a different language dispatch table
        # from the OCR wrapper. Set the PP-OCRv5 recognizer explicitly for Arabic.
        recognition = (
            {
                "text_detection_model_name": "PP-OCRv5_server_det",
                "text_recognition_model_name": "arabic_PP-OCRv5_mobile_rec",
            }
            if language == "ar"
            else {"lang": language, "ocr_version": "PP-OCRv5"}
        )
        return PPStructureV3(
            use_textline_orientation=True,
            use_table_recognition=True,
            use_seal_recognition=False,
            use_formula_recognition=False,
            use_chart_recognition=False,
            **params,
            **recognition,
        )
    if engine == "vlm":
        from paddleocr import PaddleOCRVL

        return PaddleOCRVL(
            use_layout_detection=True, format_block_content=False, **params
        )
    raise ValueError(f"Unknown Paddle pipeline {engine!r}")


def clear_model_cache():
    with _LOCK:
        _pipeline.cache_clear()


def _orientation(result):
    value = int((result.get("doc_preprocessor_res") or {}).get("angle", -1))
    if value == -1:
        return None
    if value not in (0, 90, 180, 270):
        raise ValueError(f"Unexpected page orientation {value}")
    return value


def _source_box(points, size, angle):
    """Map a rectangle/polygon on Paddle's corrected page to the caller's image."""
    import numpy as np

    region = np.asarray(points, dtype=float)
    if region.shape == (4,):
        left, top, right, bottom = region
        region = np.array([[left, top], [right, bottom]])
    else:
        region = region.reshape(-1, 2)
    if not len(region) or not np.isfinite(region).all():
        raise ValueError("Invalid Paddle region coordinates")
    x, y = region.T
    width, height = size
    if angle == 90:
        x, y = width - y, x
    elif angle == 180:
        x, y = width - x, height - y
    elif angle == 270:
        x, y = y, height - x
    box = np.array(
        [x.min() / width, y.min() / height, x.max() / width, y.max() / height]
    )
    return np.rint(np.clip(box, 0, 1) * 1000).astype(int).tolist()


def _ocr_page(result, size):
    """Retain actual word polygons and the confidence of their parent line."""
    angle = _orientation(result)
    lines = list(result["rec_texts"])
    scores = list(result["rec_scores"])
    words, boxes, confidences, levels = [], [], [], []
    if len(scores) != len(lines):
        raise ValueError("Mismatched Paddle texts and recognition scores")
    word_groups = result.get("text_word", [])
    word_regions = result.get("text_word_region", [])
    for index, line in enumerate(lines):
        if index < len(word_groups) and len(word_groups[index]):
            values, regions = word_groups[index], word_regions[index]
            level = "word"
        else:
            # Some scripts have no character-to-word segmentation. Preserve the
            # source line's measured rectangle for each token and label its scope.
            values = line.split()
            regions = [result["rec_boxes"][index]] * len(values)
            level = "line"
        if len(values) != len(regions):
            raise ValueError("Mismatched Paddle tokens and regions")
        for value, region in zip(values, regions):
            if not str(value).strip():
                continue
            words.append(str(value).strip())
            boxes.append(_source_box(region, size, angle))
            confidences.append(float(scores[index]))
            levels.append(level)
    return dict(
        text="\n".join(lines),
        words=words,
        boxes=boxes,
        scores=confidences,
        geometry_levels=levels,
        confidence_level="line",
        engine="paddle",
        orientation=angle,
    )


class _TableText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fragments = []

    def handle_data(self, text):
        self.fragments.append(text)

    def handle_endtag(self, tag):
        if tag in {"td", "th"}:
            self.fragments.append(" ")
        elif tag == "tr":
            self.fragments.append("\n")


def _structured_page(result, size, engine):
    angle = _orientation(result)
    blocks, tables, text = [], [], []
    for block in result["parsing_res_list"]:
        content = block.get("block_content") or ""
        label = str(block["block_label"])
        box = _source_box(block["block_bbox"], size, angle)
        if label == "table":
            tables.append({"box": box, "markup": content})
            parser = _TableText()
            parser.feed(content)
            parser.close()
            content = "".join(parser.fragments).strip()
        blocks.append({"label": label, "box": box, "text": content})
        text.append(content)
    # Layout blocks and table vocabulary are not word-level OCR evidence.
    # The VLM exposes no per-token confidence in this interface.
    cell_tables = []
    for table in result.get("table_res_list", []):
        cell_tables.append(
            {
                "markup": table.get("pred_html", ""),
                "cell_boxes": [
                    _source_box(box, size, angle)
                    for box in table.get("cell_box_list", [])
                ],
            }
        )
    return dict(
        text="\n".join(text),
        words=[],
        boxes=[],
        scores=[],
        engine=engine,
        orientation=angle,
        blocks=blocks,
        tables=tables,
        table_cells=cell_tables,
    )


def _read(image, language, device, engine):
    import numpy as np

    language = LANGUAGES.get(language, language)
    # Paddle expects OpenCV BGR arrays. Supplying only pixels keeps model
    # inference independent of uploaded filenames, filesystem and URLs.
    bgr = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
    with _LOCK:
        model = _pipeline(engine, "*" if engine == "vlm" else language, device)
        options = {"return_word_box": True} if engine == "paddle" else {}
        try:
            pages = list(model.predict(input=bgr, **options))
        except KeyError as exc:
            if engine == "paddle" and exc.args == ("text_word_region",):
                # PaddleX 3.3.10 omits text_word_region on pages without word boxes
                # when return_word_box=True; retry without word-box post-processing.
                pages = list(model.predict(input=bgr, return_word_box=False))
            else:
                raise
        if len(pages) != 1 or "error" in pages[0]:
            raise RuntimeError(f"{engine} did not return a valid single-page result")
        if engine == "paddle":
            return _ocr_page(pages[0], image.size)
        data = pages[0].json
        return _structured_page(data.get("res", data), image.size, engine)


def read_paddle(image, language="fr", device="cpu"):
    return _read(image, language, device, "paddle")


def read_structure(image, language="fr", device="cpu"):
    return _read(image, language, device, "structure")


def read_vlm(image, language="fr", device="gpu:0"):
    return _read(image, language, device, "vlm")
