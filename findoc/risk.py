"""Explainable review signals; optional autoencoder loaded from a verified export."""

import json
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
from research.anomaly import FEATURES, feature


@lru_cache(maxsize=1)
def detector(path):
    from research.artifacts import validate_bundle
    from research.anomaly import network
    from safetensors.torch import load_file

    root = Path(path)
    validate_bundle(root)
    model = network(len(FEATURES))
    model.load_state_dict(load_file(str(root / "autoencoder.safetensors")))
    model.eval()
    scaler = json.loads((root / "scaler.json").read_text("utf8"))
    threshold = json.loads((root / "thresholds.json").read_text("utf8"))["autoencoder"]
    return model, scaler, threshold


def assess(fields, history):
    values = dict(zip(FEATURES, feature(fields, history)))
    reasons = [
        k
        for k in (
            "tax_discrepancy",
            "duplicate_number",
            "date_invalid",
            "missing_rate",
            "negative_amount",
        )
        if values[k] > 0
    ]
    result = {
        "rule_score": max(
            values[k]
            for k in (
                "tax_discrepancy",
                "duplicate_number",
                "date_invalid",
                "missing_rate",
                "negative_amount",
            )
        ),
        "signals": reasons,
    }
    path = os.getenv("FINDOC_ANOMALY_BUNDLE")
    if path:
        import torch

        model, scaler, threshold = detector(path)
        z = np.clip(
            (np.array(list(values.values())) - scaler["center"]) / scaler["scale"],
            -50,
            50,
        )
        x = torch.tensor(z, dtype=torch.float32)
        with torch.inference_mode():
            err = (model(x) - x).square()
        score = err.mean().item()
        result.update(
            autoencoder_score=score,
            threshold=threshold,
            flagged=score >= threshold,
            largest_residual=FEATURES[int(err.argmax())],
        )
    return result
