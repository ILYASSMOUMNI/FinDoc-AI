"""Document-level anomaly experiments, with past-only supplier features per split."""

import json
import math
from collections import defaultdict
from datetime import date
from pathlib import Path
import numpy as np
from findoc.core import FIELDS, money
from research.data import rows, digest, dump
from research.artifacts import seal, versions, hardware

FEATURES = [
    "log_amount",
    "tax_discrepancy",
    "log_supplier_ratio",
    "invoices_last_30d",
    "duplicate_number",
    "date_invalid",
    "missing_rate",
    "vat_rate",
    "negative_amount",
]


def number(fields, k):
    try:
        return float(money(fields.get(k, "")))
    except ValueError:
        return 0.0


def feature(fields, history=()):
    total, sub, vat = [number(fields, k) for k in ("total", "subtotal", "vat")]
    try:
        issued = date.fromisoformat(fields.get("date", "")).toordinal()
    except ValueError:
        issued = 0
    prev = [abs(v[1]) for v in history]
    return [
        math.log1p(abs(total)),
        abs(total - sub - vat) / max(1, abs(total)),
        math.log((abs(total) + 1) / (np.median(prev) + 1)) if prev else 0,
        sum(0 <= issued - v[0] <= 30 for v in history),
        int(any(v[2] == fields.get("invoice_number") for v in history)),
        int(not issued),
        sum(not fields.get(k) for k in FIELDS) / len(FIELDS),
        vat / max(1, abs(sub)),
        int(min(total, sub, vat) < 0),
    ]


def data(root, split):
    docs = {}
    for r in rows(root):
        if r["split"] != split or r.get("anomaly") is None:
            continue
        obj = docs.setdefault(
            r["doc_id"], dict(fields={}, label=int(r["anomaly"]), source=r["source"])
        )
        obj["fields"].update(r["fields"])
    if not docs:
        raise ValueError(f"Aucune étiquette d'anomalie en {split}")
    past = defaultdict(list)
    results = []
    for uid, r in sorted(
        docs.items(), key=lambda it: (it[1]["fields"].get("date", ""), it[0])
    ):
        f = r["fields"]
        hist = past[f.get("supplier")]
        results.append((uid, feature(f, hist), r["label"], r["source"]))
        try:
            issued = date.fromisoformat(f.get("date", "")).toordinal()
        except ValueError:
            issued = 0
        hist.append((issued, number(f, "total"), f.get("invoice_number")))
    return results


def metrics(y, s, t):
    from sklearn.metrics import (
        average_precision_score,
        roc_auc_score,
        precision_recall_fscore_support,
        confusion_matrix,
    )

    pred = s >= t
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(set(y)) == 2
    return dict(
        precision=float(p),
        recall=float(r),
        f1=float(f),
        auroc=float(roc_auc_score(y, s)) if both else None,
        pr_auc=float(average_precision_score(y, s)) if both else None,
        fpr=float(fp / (tn + fp)) if tn + fp else None,
    )


def tune(y, s):
    from sklearn.metrics import precision_recall_curve

    if len(set(y)) < 2:
        raise ValueError(
            "La validation nécessite des anomalies et des exemples normaux. Augmentez le corpus."
        )
    p, r, ts = precision_recall_curve(y, s)
    f = 2 * p[:-1] * r[:-1] / np.maximum(1e-12, p[:-1] + r[:-1])
    return float(ts[np.argmax(f)])


def network(d):
    from torch import nn

    return nn.Sequential(
        nn.Linear(d, 16),
        nn.ReLU(),
        nn.Linear(16, 3),
        nn.ReLU(),
        nn.Linear(3, 16),
        nn.ReLU(),
        nn.Linear(16, d),
    )


def experiment(root, work, epochs=60, final=False):
    import torch
    import joblib
    from sklearn.ensemble import IsolationForest
    from sklearn.svm import OneClassSVM
    from sklearn.preprocessing import RobustScaler
    from safetensors.torch import save_file, load_file
    from matplotlib import pyplot as plt
    from research.artifacts import gpu_sample

    torch.manual_seed(41)
    np.random.seed(41)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    signature = dict(
        dataset=digest(Path(root) / "pages.jsonl"),
        epochs=epochs,
        features=FEATURES,
        seed=41,
    )
    spec = work / "experiment.json"
    if spec.exists() and json.loads(spec.read_text("utf8")) != signature:
        raise ValueError("Choisissez un nouveau dossier pour cette expérience.")
    dump(spec, signature)
    export = work / "export"
    export.mkdir(exist_ok=True)
    splits = {
        s: data(root, s) for s in ("train", "validation", *(["test"] if final else []))
    }
    X = {k: np.asarray([p[1] for p in v], dtype="float32") for k, v in splits.items()}
    Y = {k: np.array([p[2] for p in v]) for k, v in splits.items()}
    scaler = RobustScaler().fit(X["train"][Y["train"] == 0])
    dump(
        export / "scaler.json",
        dict(center=scaler.center_.tolist(), scale=scaler.scale_.tolist()),
    )
    Z = {k: scaler.transform(v).clip(-50, 50) for k, v in X.items()}
    normal = Z["train"][Y["train"] == 0]
    forest = IsolationForest(n_estimators=128, random_state=41, n_jobs=1).fit(normal)
    svm = OneClassSVM(nu=0.05, gamma="scale").fit(normal)
    # These sklearn files are for trusted local reconstruction only.
    joblib.dump((scaler, forest, svm), export / "classical.joblib")
    d = hardware()["device"]
    model = network(len(FEATURES)).to(d)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    ck = work / "resume.pt"
    best = float("inf")
    stale = 0
    start = 0
    history = []
    if ck.exists():
        state = torch.load(ck, map_location=d, weights_only=True)
        if signature != state["signature"]:
            raise ValueError("Répertoire déjà utilisé pour une autre expérience")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        best, stale, start, history = (
            state[k] for k in ("best", "stale", "epoch", "history")
        )
    t = torch.tensor(normal, device=d)
    v = torch.tensor(Z["validation"][Y["validation"] == 0], device=d)
    if not len(v):
        raise ValueError("Validation normale vide")
    with torch.no_grad():
        model(t[:2])  # runtime smoke
    for epoch in range(start, epochs):
        if stale >= 7:
            break
        generator = torch.Generator().manual_seed(41 + epoch)
        model.train()
        losses = []
        for ids in torch.randperm(len(t), generator=generator).split(256):
            b = t[ids]
            loss = (model(b) - b).square().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        with torch.no_grad():
            val = (model(v) - v).square().mean().item()
        history.append(
            dict(
                epoch=epoch + 1,
                loss=float(np.mean(losses)),
                val_loss=val,
                gpu=gpu_sample() if d == "cuda" else None,
            )
        )
        if val < best:
            best = val
            stale = 0
            save_file(
                {k: s.cpu().contiguous() for k, s in model.state_dict().items()},
                str(export / "autoencoder.safetensors"),
            )
        else:
            stale += 1
        torch.save(
            dict(
                signature=signature,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                best=best,
                stale=stale,
                epoch=epoch + 1,
                history=history,
            ),
            work / "resume.tmp",
        )
        (work / "resume.tmp").replace(ck)
    model.load_state_dict(load_file(str(export / "autoencoder.safetensors")))
    model.eval()
    thresholds = {}
    reports = {}
    predictions = []
    for s in ["validation", *(["test"] if final else [])]:
        z = Z[s]
        x = X[s]
        y = Y[s]
        with torch.no_grad():
            tensor = torch.tensor(z, device=d)
            err = (model(tensor) - tensor).square().cpu().numpy()
        scores = dict(
            rules=np.maximum.reduce([x[:, 1], x[:, 4], x[:, 5], x[:, 6], x[:, 8]]),
            isolation_forest=-forest.score_samples(z),
            one_class_svm=-svm.score_samples(z),
            autoencoder=err.mean(1),
        )
        reports[s] = {}
        for name, vals in scores.items():
            if s == "validation":
                thresholds[name] = tune(y, vals)
            reports[s][name] = metrics(y, vals, thresholds[name])
        for i, (uid, _, label, source) in enumerate(splits[s]):
            predictions.append(
                dict(
                    doc_id=uid,
                    split=s,
                    source=source,
                    anomaly=label,
                    scores={k: float(vals[i]) for k, vals in scores.items()},
                    main_residual=FEATURES[int(err[i].argmax())],
                )
            )
    dump(export / "training_config.json", signature)
    dump(export / "metrics.json", reports)
    dump(export / "thresholds.json", thresholds)
    dump(export / "history.json", history)
    dump(export / "examples.json", predictions[:12])
    dump(export / "predictions.json", predictions)
    dump(
        export / "errors.json",
        [
            r
            for r in predictions
            if (r["scores"]["autoencoder"] >= thresholds["autoencoder"]) != r["anomaly"]
        ],
    )
    dump(export / "versions.json", versions())
    dump(export / "features.json", FEATURES)
    fig, ax = plt.subplots()
    ax.plot([r["loss"] for r in history], label="train")
    ax.plot([r["val_loss"] for r in history], label="validation")
    ax.legend()
    fig.savefig(export / "loss.png")
    plt.close(fig)
    (export / "MODEL_CARD.md").write_text(
        "# Détection d’anomalies\n\nLes scores caractérisent des écarts aux exemples normaux. Examiner la provenance de chaque cohorte et la contribution des variables. Le jeu synthétique introduit des incohérences arithmétiques et ne mesure pas la fraude réelle.\n",
        encoding="utf8",
    )
    seal(export, signature)
    return reports
