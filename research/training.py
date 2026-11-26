"""Colab training entry point shared by Base, Large, Donut and Optuna."""

import gc
import json
import math
import random
import shutil
import time
from collections import OrderedDict
from pathlib import Path
from PIL import Image, ImageEnhance
from research.data import rows, dump, digest
from research.artifacts import hardware, gpu_sample, versions, seal
from research.evaluate import load_lines, score, key
from findoc.core import FIELDS, LABELS
from findoc.models import windows, infer_loaded

BASES = {
    "layout-base": "microsoft/layoutlmv3-base",
    "layout-large": "microsoft/layoutlmv3-large",
    "donut": "naver-clova-ix/donut-base",
}


def prepare_model(name, cfg):
    from transformers import (
        AutoProcessor,
        AutoModelForTokenClassification,
        VisionEncoderDecoderModel,
    )

    checkpoint = cfg.get("checkpoint", BASES[name])
    revision = {"revision": cfg["revision"]} if cfg.get("revision") else {}
    if name == "donut":
        p = AutoProcessor.from_pretrained(checkpoint, **revision)
        m = VisionEncoderDecoderModel.from_pretrained(checkpoint, **revision)
        p.image_processor.size = {
            "height": cfg.get("height", 960),
            "width": cfg.get("width", 720),
        }
        m.config.decoder_start_token_id = p.tokenizer.bos_token_id
        m.config.pad_token_id = p.tokenizer.pad_token_id
        m.config.eos_token_id = p.tokenizer.eos_token_id
        for k in ("decoder_start_token_id", "pad_token_id", "eos_token_id"):
            setattr(m.generation_config, k, getattr(m.config, k))
    else:
        p = AutoProcessor.from_pretrained(checkpoint, apply_ocr=False, **revision)
        m = AutoModelForTokenClassification.from_pretrained(
            checkpoint,
            **revision,
            id2label=dict(enumerate(LABELS)),
            label2id={v: i for i, v in enumerate(LABELS)},
            classifier_dropout=cfg.get("dropout", 0.1),
        )
    return p, m


class Pages:
    def __init__(self, root, items, processor, name, cfg, training=False):
        self.root = Path(root)
        self.items = items
        self.processor = processor
        self.name = name
        self.aug = cfg.get("contrast", 0.0) if training else 0.0
        self.parts = []
        for i, r in enumerate(items):
            if name == "donut":
                s = json.dumps(
                    r["fields"],
                    sort_keys=True,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                ids = processor.tokenizer(s, add_special_tokens=False).input_ids + [
                    processor.tokenizer.eos_token_id
                ]
                if len(ids) > cfg.get("target_length", 512):
                    raise ValueError("Cible JSON trop longue")
                self.parts.append((i, {"labels": ids}))
            else:
                chunks, align = windows(
                    processor, None, r["words"], r["boxes"], cfg.get("length", 512)
                )
                seen = set()
                for chunk, indices in zip(chunks, align):
                    labels = []
                    for w in indices:
                        labels.append(
                            LABELS.index(r["labels"][w])
                            if w is not None and w not in seen
                            else -100
                        )
                        if w is not None:
                            seen.add(w)
                    if any(v != -100 for v in labels):
                        self.parts.append((i, dict(chunk, labels=labels)))
        if not self.parts:
            raise ValueError("Partition supervisée vide")
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.parts)

    def __getitem__(self, index):
        i, part = self.parts[index]
        if self.aug or i not in self.cache:
            with Image.open(self.root / self.items[i]["image"]) as src:
                image = src.convert("RGB")
                if self.aug:
                    image = ImageEnhance.Contrast(image).enhance(
                        random.uniform(1 - self.aug, 1 + self.aug)
                    )
                pix = self.processor.image_processor(
                    image, return_tensors="pt"
                ).pixel_values[0]
            if not self.aug:
                self.cache[i] = pix
                if len(self.cache) > 12:
                    self.cache.popitem(last=False)
        else:
            pix = self.cache[i]
        return dict(part, pixel_values=pix)


class Pad:
    def __init__(self, pad):
        self.pad = pad

    def __call__(self, batch):
        import torch

        out = {"pixel_values": torch.stack([r["pixel_values"] for r in batch])}
        for k in ("input_ids", "labels", "bbox", "attention_mask"):
            if k not in batch[0]:
                continue
            width = max(len(r[k]) for r in batch)
            fill = {
                "input_ids": self.pad,
                "labels": -100,
                "bbox": [0, 0, 0, 0],
                "attention_mask": 0,
            }[k]
            out[k] = torch.tensor([r[k] + [fill] * (width - len(r[k])) for r in batch])
        return out


def gpu_probe(model, dataset, collate, info, name, cap):
    """Exercise an actual training forward/backward pass before selecting a microbatch."""
    import torch

    idx = max(range(len(dataset)), key=lambda j: len(dataset.parts[j][1]["labels"]))
    sample = dataset[idx]
    upper = min(
        cap,
        max(1, int(info.get("free_gib", 2) / (1.1 if name == "layout-base" else 2.3))),
    )
    size = 1 if info["device"] == "cpu" else max(1, 2 ** int(math.log2(upper)))
    cuda = info["device"] == "cuda"
    # AdamW allocates its moment tensors on the first optimizer step.
    optimizer_bytes = 3 * sum(
        p.numel() * p.element_size() for p in model.parameters() if p.requires_grad
    )
    while True:
        try:
            batch = {
                k: v.to(info["device"]) for k, v in collate([sample] * size).items()
            }
            with torch.autocast(
                "cuda",
                enabled=info["device"] == "cuda",
                dtype=torch.bfloat16 if info.get("bf16") else torch.float16,
            ):
                loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise ValueError("Perte non finie au test de démarrage")
            loss.backward()
            if cuda:
                free, _ = torch.cuda.mem_get_info()
                reusable = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
                if free + reusable < optimizer_bytes:
                    raise torch.OutOfMemoryError(
                        "VRAM insuffisante pour les états AdamW"
                    )
            model.zero_grad(set_to_none=True)
            return size
        except torch.OutOfMemoryError:
            if size == 1:
                raise
            size //= 2
        finally:
            model.zero_grad(set_to_none=True)
            if "batch" in locals():
                del batch
            if "loss" in locals():
                del loss
            gc.collect()
            torch.cuda.empty_cache()


def predict(
    root,
    selected,
    processor,
    model,
    name,
    device,
    ocr_file,
    out,
    split,
    length=512,
    weights_sha256=None,
):
    import torch
    from research.ocr_experiment import _PeakMemory

    ocr = {key(r): r for r in load_lines(ocr_file)} if name != "donut" else {}
    sha = digest(Path(root) / "pages.jsonl")
    records = []
    if any(
        p.get("manifest_sha256") != sha or p["split"] != split for p in ocr.values()
    ):
        raise ValueError("Cache OCR d'une autre cohorte")
    model.eval()
    for r in selected:
        with (
            Image.open(Path(root) / r["image"]) as im,
            _PeakMemory("gpu:0" if device == "cuda" else "cpu") as mem,
        ):
            evidence = {} if name == "donut" else ocr[key(r)]
            if evidence.get("engine") == "academic" and evidence.get("orientation"):
                im = im.rotate(-evidence["orientation"], expand=True, fillcolor="white")
            t = time.perf_counter()
            p = infer_loaded(
                processor,
                model,
                "donut" if name == "donut" else "layout",
                im,
                evidence,
                device,
                length,
            )
            if device == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t) * 1000
        records.append(
            dict(
                p,
                doc_id=r["doc_id"],
                page=r["page"],
                split=split,
                engine=name,
                weights_sha256=weights_sha256,
                manifest_sha256=sha,
                latency_ms=ms + evidence.get("ocr_ms", 0),
                model_ms=ms,
                peak_ram_mb=max(mem.rss / 2**20, evidence.get("peak_ram_mb") or 0),
                peak_vram_mb=max(
                    mem.vram / 2**20 if mem.vram else 0,
                    evidence.get("peak_vram_mb") or 0,
                )
                or None,
            )
        )
    with Path(out).open("w", encoding="utf8") as f:
        for p in records:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    return records


def budget_pages(items, limit, seed):
    """Interleave source/language strata in exploratory runs of a mixed dataset."""
    if not limit or len(items) <= limit:
        return items
    groups = {}
    for row in items:
        groups.setdefault((row["source"], row["language"]), []).append(row)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    chosen = []
    while len(chosen) < limit:
        for group in groups.values():
            if group:
                chosen.append(group.pop())
            if len(chosen) == limit:
                break
    return chosen


def train(root, work, name, ocr_file=None, cfg=None, trial=None):
    from transformers import (
        Trainer,
        TrainingArguments,
        TrainerCallback,
        EarlyStoppingCallback,
        set_seed,
    )
    from transformers.trainer_utils import get_last_checkpoint

    cfg = cfg or {}
    set_seed(cfg.get("seed", 41))
    root, work = Path(root), Path(work)
    info = hardware()
    d = info["device"]
    if d != "cuda" and not cfg.get("allow_cpu"):
        raise RuntimeError("Activez le GPU Colab.")
    work.mkdir(parents=True, exist_ok=True)
    checkpoint = cfg.get("checkpoint", BASES[name])
    if not Path(checkpoint).exists() and not cfg.get("revision"):
        from huggingface_hub import HfApi

        existing = work / "experiment.json"
        saved = (
            json.loads(existing.read_text("utf8"))["cfg"] if existing.exists() else {}
        )
        cfg = dict(
            cfg, revision=saved.get("revision") or HfApi().model_info(checkpoint).sha
        )
    signature = dict(
        model=name,
        cfg=cfg,
        dataset_sha256=digest(root / "pages.jsonl"),
        ocr_sha256=digest(ocr_file) if name != "donut" else None,
    )
    spec = work / "experiment.json"
    if spec.exists() and json.loads(spec.read_text("utf8")) != signature:
        raise ValueError("Configuration modifiée. Choisissez un autre RUN_ID.")
    dump(spec, signature)
    export = work / "export"
    if (export / "manifest.json").exists():
        from research.artifacts import validate_bundle

        validate_bundle(export)
        return json.loads((export / "metrics.json").read_text("utf8"))
    selected = [r for r in rows(root) if r["split"] in ("train", "validation")]

    def examples(split):
        items = [
            r
            for r in selected
            if r["split"] == split and "kie" in r.get("tasks", ["kie"]) and r["fields"]
        ]
        if split == "train" and cfg.get("regime", "mixed") != "mixed":
            items = [
                r
                for r in items
                if ("synthetic" if r["source"] == "synthetic-ma" else "real")
                == cfg["regime"]
            ]
        if name != "donut":
            items = [
                r
                for r in items
                if set(r["fields"]) <= set(r.get("span_fields", r["fields"]))
            ]
        limit = cfg.get("limit_" + split)
        return budget_pages(items, limit, cfg.get("seed", 41))

    p, m = prepare_model(name, cfg)
    if cfg.get("checkpointing", name != "layout-base"):
        if m.supports_gradient_checkpointing:
            m.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if name == "donut":
                m.decoder.config.use_cache = False
        else:
            print(
                f"{m.__class__.__name__} ne prend pas en charge le gradient "
                "checkpointing. Le test VRAM ajustera le micro-lot.",
                flush=True,
            )
    m.to(d)
    trainset = Pages(root, examples("train"), p, name, cfg, True)
    valset = Pages(root, examples("validation"), p, name, cfg)
    collate = Pad(p.tokenizer.pad_token_id)
    batch = gpu_probe(m, trainset, collate, info, name, cfg.get("batch_cap", 32))
    effective = cfg.get("effective_batch", 32)
    batch = min(batch, effective)
    accumulation = math.ceil(effective / batch)
    interval = min(250, max(1, math.ceil(len(trainset) / (batch * accumulation))))
    checkpoints = work / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    args = TrainingArguments(
        output_dir=str(checkpoints),
        seed=cfg.get("seed", 41),
        data_seed=cfg.get("seed", 41),
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch,
        gradient_accumulation_steps=accumulation,
        num_train_epochs=cfg.get("epochs", 10),
        eval_strategy="steps",
        save_strategy="steps",
        eval_steps=interval,
        save_steps=interval,
        logging_strategy="steps",
        logging_steps=min(10, interval),
        eval_accumulation_steps=1,
        prediction_loss_only=True,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        learning_rate=cfg.get("lr", 3e-5),
        weight_decay=cfg.get("decay", 0.01),
        warmup_ratio=cfg.get("warmup", 0.08),
        lr_scheduler_type="linear",
        max_grad_norm=1.0,
        optim="adamw_torch",
        bf16=bool(info.get("bf16")),
        fp16=d == "cuda" and not info.get("bf16"),
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=cfg.get("workers", 2),
        dataloader_pin_memory=d == "cuda",
    )

    class Monitor(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            with (work / "telemetry.jsonl").open("a", encoding="utf8") as f:
                f.write(
                    json.dumps(
                        dict(step=state.global_step, metrics=logs, gpu=gpu_sample())
                    )
                    + "\n"
                )

        def on_evaluate(self, args, state, control, metrics=None, **kw):
            if trial:
                import optuna

                trial.report(-metrics["eval_loss"], state.global_step)
                if trial.should_prune():
                    raise optuna.TrialPruned()

    trainer = Trainer(
        model=m,
        args=args,
        train_dataset=trainset,
        eval_dataset=valset,
        data_collator=collate,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=cfg.get("patience", 2)),
            Monitor(),
        ],
    )
    # VisionEncoderDecoder forwards unknown loss kwargs into DonutSwin under Transformers 4.49.
    if name == "donut":
        trainer.model_accepts_loss_kwargs = False
    result = trainer.train(resume_from_checkpoint=get_last_checkpoint(str(checkpoints)))
    export.mkdir(exist_ok=True)
    p.save_pretrained(export / "model")
    m.save_pretrained(export / "model", safe_serialization=True)
    dump(
        export / "training_config.json",
        dict(
            signature=signature,
            hardware=info,
            microbatch=batch,
            arguments=args.to_dict(),
            best_checkpoint=trainer.state.best_model_checkpoint,
            training_metrics=result.metrics,
        ),
    )
    dump(
        export / "dataset.json",
        dict(
            manifest_sha256=signature["dataset_sha256"],
            training_samples=len(trainset),
            validation_samples=len(valset),
        ),
    )
    dump(export / "labels.json", LABELS)
    if (root / "provenance.json").is_file():
        shutil.copy2(root / "provenance.json", export / "data-provenance.json")
    dump(export / "history.json", trainer.state.log_history)
    dump(export / "versions.json", versions())
    shutil.copy2(work / "telemetry.jsonl", export / "telemetry.jsonl")
    val = [r for r in selected if r["split"] == "validation"]
    if cfg.get("limit_validation"):
        val = budget_pages(val, cfg["limit_validation"], cfg.get("seed", 41))
    pred = predict(
        root,
        val,
        p,
        m,
        name,
        d,
        ocr_file,
        export / "validation.jsonl",
        "validation",
        cfg.get("length", 512),
        digest(export / "model" / "model.safetensors"),
    )
    metrics, errors = score(val, {key(v): v for v in pred})
    if name != "donut":
        from research.evaluate import entity_scores

        def labelled_pages():
            for row in examples("validation"):
                with Image.open(root / row["image"]) as image:
                    output = infer_loaded(
                        p,
                        m,
                        "layout",
                        image,
                        row,
                        d,
                        cfg.get("length", 512),
                        return_tags=True,
                    )
                yield (
                    row["labels"],
                    output["word_labels"],
                    set(row.get("supervised_fields", FIELDS)),
                )

        dump(export / "ner-annotated-tokens.json", entity_scores(labelled_pages()))
    dump(export / "metrics.json", metrics)
    dump(export / "examples.json", pred[:5])
    dump(export / "errors.json", errors)
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots()
    for label in ("loss", "eval_loss"):
        points = [
            (v["step"], v[label]) for v in trainer.state.log_history if label in v
        ]
        if points:
            ax.plot(*zip(*points), label=label, marker=".")
    ax.set(xlabel="Pas", ylabel="Perte")
    ax.legend()
    fig.savefig(export / "loss.png")
    plt.close(fig)
    (export / "MODEL_CARD.md").write_text(
        f"# {name}\n\nPoids adaptés depuis {checkpoint} (révision {cfg.get('revision', 'locale')}). Régime {cfg.get('regime', 'mixed')}. "
        f"Évaluation de validation, micro-F1 {metrics['f1']}. Examiner errors.json, les licences des sources et le test réel avant toute promotion.\n",
        encoding="utf8",
    )
    seal(export, signature)
    return metrics
