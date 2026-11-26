"""Offline integration fixtures for both training APIs. Produces no production weights."""

import json
import os
import sys
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw
from research.data import digest
from research.training import train
from research.artifacts import validate_bundle


def smoke(base):
    import torch
    from tokenizers import ByteLevelBPETokenizer
    from transformers import (
        LayoutLMv3Config,
        LayoutLMv3TokenizerFast,
        LayoutLMv3Processor,
        LayoutLMv3ImageProcessor,
        LayoutLMv3ForTokenClassification,
        DonutSwinConfig,
        DonutSwinModel,
        DonutImageProcessor,
        DonutProcessor,
        XLMRobertaTokenizerFast,
        MBartConfig,
        MBartForCausalLM,
        VisionEncoderDecoderModel,
    )
    import sentencepiece as spm
    from findoc.core import LABELS

    torch.set_num_threads(1)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    root = base / "data"
    root.mkdir()
    records = []
    for i, split in enumerate(["train", "train", "validation"]):
        img = Image.new("RGB", (128, 128), "white")
        ImageDraw.Draw(img).text((8, 20), "Total 120", fill="black")
        img.save(root / f"{i}.png")
        records.append(
            dict(
                doc_id=str(i),
                source="fixture",
                page=1,
                image=f"{i}.png",
                split=split,
                fields={"total": "120.00"},
                words=["Total", "120"],
                boxes=[[10, 100, 200, 150], [240, 100, 350, 150]],
                labels=["O", "B-total"],
                language="en",
                template="tiny",
            )
        )
    manifest = root / "pages.jsonl"
    manifest.write_text("\n".join(map(json.dumps, records)), encoding="utf8")
    ocr = base / "ocr.jsonl"
    ocr.write_text(
        json.dumps(dict(records[-1], manifest_sha256=digest(manifest), ocr_ms=0)),
        encoding="utf8",
    )
    text = base / "text.txt"
    text.write_text('Total 120.00 {"total":"120.00"}\n' * 20)
    for name in ("layout-base", "donut"):
        ck = base / name
        ck.mkdir()
        if name == "layout-base":
            b = ByteLevelBPETokenizer()
            b.train(
                files=[str(text)],
                vocab_size=270,
                special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"],
            )
            b.save_model(str(ck))
            tok = LayoutLMv3TokenizerFast(
                vocab_file=str(ck / "vocab.json"), merges_file=str(ck / "merges.txt")
            )
            proc = LayoutLMv3Processor(
                LayoutLMv3ImageProcessor(
                    apply_ocr=False, size={"width": 32, "height": 32}
                ),
                tok,
            )
            model = LayoutLMv3ForTokenClassification(
                LayoutLMv3Config(
                    vocab_size=len(tok),
                    hidden_size=48,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    intermediate_size=64,
                    coordinate_size=8,
                    shape_size=8,
                    input_size=32,
                    patch_size=16,
                    id2label=dict(enumerate(LABELS)),
                    label2id={x: i for i, x in enumerate(LABELS)},
                )
            )
        else:
            spm.SentencePieceTrainer.train(
                input=str(text),
                model_prefix=str(ck / "tiny"),
                vocab_size=32,
                hard_vocab_limit=False,
                model_type="unigram",
                minloglevel=2,
            )
            tok = XLMRobertaTokenizerFast(vocab_file=str(ck / "tiny.model"))
            proc = DonutProcessor(
                DonutImageProcessor(size={"width": 64, "height": 64}), tok
            )
            enc = DonutSwinModel(
                DonutSwinConfig(
                    image_size=64,
                    patch_size=4,
                    embed_dim=16,
                    depths=[1, 1],
                    num_heads=[2, 4],
                    window_size=4,
                )
            )
            decoder = MBartForCausalLM(
                MBartConfig(
                    vocab_size=len(tok),
                    d_model=32,
                    decoder_layers=1,
                    decoder_attention_heads=2,
                    decoder_ffn_dim=64,
                    max_position_embeddings=64,
                    is_decoder=True,
                    add_cross_attention=True,
                )
            )
            model = VisionEncoderDecoderModel(encoder=enc, decoder=decoder)
        proc.save_pretrained(ck)
        model.save_pretrained(ck)
        res = train(
            root,
            base / (name + "-run"),
            name,
            ocr,
            dict(
                checkpoint=str(ck),
                allow_cpu=True,
                checkpointing=False,
                epochs=1,
                length=64,
                width=64,
                height=64,
                effective_batch=2,
                batch_cap=1,
                workers=0,
            ),
        )
        validate_bundle(base / (name + "-run") / "export")
        print(name, "valid bundle", res["pages"], flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
        p.mkdir(parents=True, exist_ok=False)
        smoke(p)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            smoke(Path(tmp))
