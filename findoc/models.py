"""Lazy, offline inference for locally exported document models."""

import json
import os
from functools import lru_cache
from threading import RLock
from pathlib import Path
from findoc.core import FIELDS, canonical

MODEL_LOCK = RLock()


def parse_generated(raw):
    try:

        def unique(items):
            obj = dict(items)
            if len(obj) != len(items):
                raise ValueError("Duplicate JSON key")
            return obj

        obj = json.loads(raw, object_pairs_hook=unique)
        if (
            not isinstance(obj, dict)
            or set(obj) - set(FIELDS)
            or any(type(v) is not str for v in obj.values())
        ):
            return {}, False
        return {k: canonical(k, v) for k, v in obj.items() if v.strip()}, True
    except (ValueError, TypeError):
        return {}, False


@lru_cache(maxsize=1)
def load_model(directory, kind, device):
    import torch
    from transformers import (
        AutoModelForTokenClassification,
        AutoProcessor,
        VisionEncoderDecoderModel,
    )

    if device == "cpu":
        torch.set_num_threads(int(os.getenv("FINDOC_CPU_THREADS", "2")))
    if kind in {"layout-ort", "layout-int8"}:
        from research.optimize import ORTModel
        from transformers import AutoConfig

        root = Path(directory)
        if device != "cpu":
            raise ValueError("Cet export ORT a été configuré pour CPU")
        processor = AutoProcessor.from_pretrained(
            root / "processor", apply_ocr=False, local_files_only=True
        )
        model = ORTModel(
            root / ("layout.onnx" if kind == "layout-ort" else "layout-int8.onnx"),
            AutoConfig.from_pretrained(root / "processor", local_files_only=True),
        )
        return processor, model
    if kind not in {"layout", "donut"}:
        raise ValueError("Architecture inconnue")
    processor = AutoProcessor.from_pretrained(
        directory,
        local_files_only=True,
        **({"apply_ocr": False} if kind == "layout" else {}),
    )
    cls = (
        AutoModelForTokenClassification
        if kind == "layout"
        else VisionEncoderDecoderModel
    )
    precision = (
        os.getenv("FINDOC_INFER_DTYPE", "fp32") if device.startswith("cuda") else "fp32"
    )
    if precision not in {"fp32", "fp16", "bf16"} or (
        precision == "bf16" and not torch.cuda.is_bf16_supported()
    ):
        raise ValueError("Précision indisponible sur ce matériel")
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[
        precision
    ]
    model = (
        cls.from_pretrained(
            directory, local_files_only=True, use_safetensors=True, torch_dtype=dtype
        )
        .eval()
        .to(device)
    )
    return processor, model


def windows(processor, image, words, boxes, max_length=512):
    if not words:
        return [], []
    # Use the fast tokenizer separately to avoid materializing the image for every overlap.
    encoded = processor.tokenizer(
        words,
        boxes=boxes,
        truncation=True,
        max_length=max_length,
        stride=min(64, max_length // 4),
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
    )
    output = []
    align = []
    for i, ids in enumerate(encoded["input_ids"]):
        output.append(
            {key: encoded[key][i] for key in ("input_ids", "bbox", "attention_mask")}
        )
        align.append(
            [
                (w if w is not None and start == 0 else None)
                for w, (start, _) in zip(
                    encoded.word_ids(i), encoded["offset_mapping"][i]
                )
            ]
        )
    return output, align


def infer_loaded(
    processor, model, kind, image, ocr, device, max_length=512, return_tags=False
):
    import torch

    with torch.inference_mode():
        pixels = processor.image_processor(
            image.convert("RGB"), return_tensors="pt"
        ).pixel_values.to(device=device, dtype=getattr(model, "dtype", torch.float32))
        if kind == "donut":
            ids = model.generate(
                pixels,
                max_new_tokens=min(
                    512, model.decoder.config.max_position_embeddings - 2
                ),
                do_sample=False,
                num_beams=1,
            )
            raw = processor.tokenizer.decode(ids[0], skip_special_tokens=True).strip()
            fields, valid = parse_generated(raw)
            return dict(
                fields=fields, valid_json=valid, raw=raw, scores={}, engine="donut"
            )
        chunks, alignment = windows(
            processor, image, ocr["words"], ocr["boxes"], max_length
        )
        best = {}
        batch_size = (
            max(1, int(os.getenv("FINDOC_WINDOW_BATCH", "8")))
            if device.startswith("cuda")
            else 1
        )
        for start in range(0, len(chunks), batch_size):
            group = chunks[start : start + batch_size]
            width = max(len(c["input_ids"]) for c in group)
            batch = {}
            for k, fill in (
                ("input_ids", processor.tokenizer.pad_token_id),
                ("attention_mask", 0),
                ("bbox", [0, 0, 0, 0]),
            ):
                batch[k] = torch.tensor(
                    [c[k] + [fill] * (width - len(c[k])) for c in group], device=device
                )
            logits = model(
                pixel_values=pixels.expand(len(group), -1, -1, -1), **batch
            ).logits
            scores, ids = logits.softmax(-1).max(-1)
            for indices, probs, tags in zip(
                alignment[start : start + len(group)], scores.tolist(), ids.tolist()
            ):
                for index, score, num in zip(indices, probs, tags):
                    if index is not None and score > best.get(index, (0, None))[0]:
                        best[index] = (score, model.config.id2label[num])
        spans = {}
        current = None
        for index, word in enumerate(ocr["words"]):
            conf, tag = best.get(index, (0, "O"))
            if tag == "O":
                current = None
                continue
            prefix, field = tag.split("-", 1)
            if prefix == "B" or current != field:
                spans.setdefault(field, []).append([])
            spans[field][-1].append((word, conf))
            current = field
        fields = {}
        scores = {}
        for field, options in spans.items():
            if field not in FIELDS:
                continue
            candidate = max(options, key=lambda x: sum(c for _, c in x) / len(x))
            try:
                fields[field] = canonical(field, " ".join(w for w, _ in candidate))
                scores[field] = sum(c for _, c in candidate) / len(candidate)
            except ValueError:
                continue
        result = dict(fields=fields, scores=scores, valid_json=True, engine="layout")
        if return_tags:
            result["word_labels"] = [
                best.get(i, (0, "O"))[1] for i in range(len(ocr["words"]))
            ]
        return result


def infer(directory, kind, image, ocr, device=None):
    if device is None:
        device = (
            "cpu"
            if kind in {"layout-ort", "layout-int8"}
            else os.getenv("FINDOC_DEVICE", "cpu")
        )
    with MODEL_LOCK:
        p, m = load_model(str(Path(directory).resolve()), kind, device)
        return infer_loaded(p, m, kind, image, ocr, device)
