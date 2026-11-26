"""Explicit model registration, promotion and rollback with immutable evaluation references."""

import argparse
import json
import os
from pathlib import Path
from research.artifacts import validate_bundle
from research.data import digest, dump
from research.evaluate import load_lines, fit_calibration


def promote(bundle, comparison, manifest, policy_dir, name, license_review, thresholds):
    from findoc.models import load_model
    import mlflow
    from mlflow import MlflowClient

    bundle = Path(bundle).resolve()
    record = validate_bundle(bundle)["metadata"]
    report = json.loads(Path(comparison).read_text("utf8"))
    model = record["model"]
    kind = "donut" if model == "donut" else "layout"
    if (
        report["split"] != "test"
        or report["manifest_sha256"] != record["dataset_sha256"]
        or digest(manifest) != report["manifest_sha256"]
    ):
        raise ValueError("Évaluation finale non appariée")
    m = report["models"][name]
    if m.get("weights_sha256") != digest(bundle / "model" / "model.safetensors"):
        raise ValueError("Les poids du modèle diffèrent des poids évalués")
    real = m.get("by_data_kind", {}).get("real", {})
    if not real.get("support"):
        raise ValueError("Une cohorte réelle annotée est nécessaire à la promotion")
    if not thresholds or not license_review.strip():
        raise ValueError("Renseignez les seuils d'acceptation et la revue de licence")
    for metric, minimum in thresholds.items():
        if (
            metric not in ("f1", "field_exact_match", "numeric_accuracy")
            or not isinstance(minimum, (int, float))
            or not 0 <= minimum <= 1
            or real.get(metric) is None
            or real[metric] < minimum
        ):
            raise ValueError("Critère non satisfait: " + metric)
    pred = load_lines(bundle / "validation.jsonl")
    cal = fit_calibration(
        [r for r in load_lines(manifest) if r["split"] == "validation"], pred
    )
    load_model(str(bundle / "model"), kind, "cpu")
    policy_dir = Path(policy_dir)
    policy_dir.mkdir(parents=True, exist_ok=True)
    active = policy_dir / "active.json"
    policy = (
        json.loads(active.read_text("utf8"))
        if active.exists()
        else {"modes": {}, "calibration": {}}
    )
    mlflow.set_experiment("FinDoc-promotion")
    with mlflow.start_run() as run:
        mlflow.log_params(
            dict(
                dataset=report["manifest_sha256"],
                model=model,
                license_review=license_review,
            )
        )
        mlflow.log_artifacts(str(bundle), artifact_path="bundle")
        mlflow.log_artifact(str(comparison))
        mlflow.log_params({"min_" + k: v for k, v in thresholds.items()})
        mlflow.log_metrics({k: v for k, v in m.items() if type(v) in (int, float)})
        client = MlflowClient()
        reg = "FinDoc-extraction"
        if not any(r.name == reg for r in client.search_registered_models()):
            client.create_registered_model(reg)
        version = client.create_model_version(
            reg, source=mlflow.get_artifact_uri("bundle"), run_id=run.info.run_id
        )
    spec = dict(
        name=name, kind=kind, path=str(bundle / "model"), version=version.version
    )
    policy["modes"].setdefault("balanced", {})["primary"] = spec
    policy["modes"].setdefault("high", {})["secondary"] = spec
    policy["calibration"][name] = cal
    policy.update(
        registered_model=reg,
        version=version.version,
        comparison_sha256=digest(comparison),
        acceptance=thresholds,
    )
    snapshot = policy_dir / f"version-{version.version}.json"
    dump(snapshot, policy)
    activate(snapshot, active)


def activate(snapshot, active):
    from mlflow import MlflowClient

    policy = json.loads(Path(snapshot).read_text("utf8"))
    for mode in policy["modes"].values():
        for slot in ("primary", "secondary"):
            if slot in mode:
                validate_bundle(Path(mode[slot]["path"]).parent)
    temp = Path(active).with_suffix(".tmp")
    dump(temp, policy)
    MlflowClient().set_registered_model_alias(
        policy["registered_model"], "production", policy["version"]
    )
    os.replace(temp, active)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="action", required=True)
    r = s.add_parser("rollback")
    r.add_argument("snapshot")
    r.add_argument("active")
    m = s.add_parser("promote")
    for k in (
        "bundle",
        "comparison",
        "manifest",
        "policy_dir",
        "name",
        "license_review",
        "thresholds",
    ):
        m.add_argument(k)
    a = vars(p.parse_args())
    act = a.pop("action")
    if act == "rollback":
        activate(**a)
    else:
        a["thresholds"] = json.loads(a["thresholds"])
        promote(**a)
