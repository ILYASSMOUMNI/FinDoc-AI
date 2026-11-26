"""Export a selected LayoutLM classifier and benchmark variants in fresh CPU processes."""

import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from research.artifacts import seal, validate_bundle
from research.data import dump, rows
from research.evaluate import compare
from research.training import predict


def export_graph(model_dir, out):
    import torch
    import onnx
    from onnxruntime.quantization import quantize_dynamic, QuantType
    from findoc.models import load_model

    p, m = load_model(str(model_dir), "layout", "cpu")

    class Graph(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, bbox, attention_mask, pixel_values):
            return self.model(
                input_ids=input_ids,
                bbox=bbox,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
            ).logits

    path = Path(out) / "layout.onnx"
    names = ["input_ids", "bbox", "attention_mask", "pixel_values"]
    shape = p.image_processor.size
    inp = (
        torch.ones(1, 16, dtype=torch.long),
        torch.zeros(1, 16, 4, dtype=torch.long),
        torch.ones(1, 16, dtype=torch.long),
        torch.zeros(1, 3, shape["height"], shape["width"]),
    )
    torch.onnx.export(
        Graph(m).eval(),
        inp,
        str(path),
        input_names=names,
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={k: {0: "batch", 1: "tokens"} for k in [*names[:3], "logits"]}
        | {"pixel_values": {0: "batch"}},
    )
    p.save_pretrained(Path(out) / "processor")
    m.config.save_pretrained(Path(out) / "processor")
    load_model.cache_clear()
    del p, m
    onnx.checker.check_model(str(path))
    quantize_dynamic(
        str(path),
        str(Path(out) / "layout-int8.onnx"),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )


class ORTModel:
    def __init__(self, path, config):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("FINDOC_CPU_THREADS", "2"))
        opts.inter_op_num_threads = 1
        self.s = ort.InferenceSession(
            str(path), opts, providers=["CPUExecutionProvider"]
        )
        self.config = config

    def eval(self):
        return self

    def __call__(self, **kw):
        import torch

        vals = {v.name: kw[v.name].detach().cpu().numpy() for v in self.s.get_inputs()}
        return SimpleNamespace(logits=torch.from_numpy(self.s.run(["logits"], vals)[0]))


def worker(root, model_dir, ocr, split, variant, out, length=512):
    from transformers import AutoProcessor, AutoConfig
    from findoc.models import load_model

    t = time.perf_counter()
    if variant == "original":
        p, m = load_model(str(model_dir), "layout", "cpu")
    else:
        p = AutoProcessor.from_pretrained(
            out / "processor", apply_ocr=False, local_files_only=True
        )
        m = ORTModel(
            out / ("layout.onnx" if variant == "ort" else "layout-int8.onnx"),
            AutoConfig.from_pretrained(out / "processor"),
        )
    load_ms = (time.perf_counter() - t) * 1000
    ref = [r for r in rows(root) if r["split"] == split]
    predict(
        root,
        ref,
        p,
        m,
        "layout-base",
        "cpu",
        ocr,
        out / (variant + ".jsonl"),
        split,
        length,
    )
    dump(out / (variant + "-profile.json"), {"load_ms": load_ms})


def optimize(root, bundle, ocr, out, split="validation"):
    root, bundle, out = map(Path, (root, bundle, out))
    meta = validate_bundle(bundle)["metadata"]
    if meta.get("model") not in ("layout-base", "layout-large"):
        raise ValueError("L’export ONNX implémenté cible uniquement LayoutLMv3")
    out.mkdir(parents=True, exist_ok=True)
    export_graph(bundle / "model", out)
    files = {}
    for variant in ("original", "ort", "int8"):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "research.optimize",
                str(root),
                str(bundle / "model"),
                str(ocr),
                split,
                variant,
                str(out),
                str(meta.get("cfg", {}).get("length", 512)),
            ],
            check=True,
        )
        files[variant] = out / (variant + ".jsonl")
    report = compare(root / "pages.jsonl", files, split, out)
    seal(
        out,
        dict(
            source_model=meta["model"],
            split=split,
            dataset_sha256=meta["dataset_sha256"],
        ),
    )
    return report


if __name__ == "__main__":
    root, model, ocr, split, variant, out, *length = sys.argv[1:]
    worker(Path(root), Path(model), ocr, split, variant, Path(out), *map(int, length))
