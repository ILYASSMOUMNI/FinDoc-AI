"""Notebook operations run in an isolated, versioned Python environment."""

import gc
import json
import os

os.environ["MPLBACKEND"] = "Agg"
import shutil
import sys
import time
from pathlib import Path
from research.artifacts import hardware, versions, validate_bundle, track
from research.data import generate, verify, rows, digest, dump
from research.evaluate import compare, load_lines, fit_calibration


def run(stage, c):
    home = Path(c["home"])
    ds = home / "datasets" / c["dataset"]
    exp = home / "experiments" / c["dataset"] / c["run_id"]
    exp.mkdir(parents=True, exist_ok=True)
    env = hardware()
    name = {3: "layout-base", 4: "layout-large", 5: "donut"}.get(stage)
    stage_dir = exp / f"{stage:02}"
    stage_dir.mkdir(exist_ok=True)
    report = stage_dir / "result.json"
    split = c.get("split", "validation")
    if (
        split not in ("validation", "test")
        or split == "test"
        and not c.get("final_frozen")
    ):
        raise ValueError("Geler la sélection et les seuils avant l’évaluation finale.")
    if stage == 0:
        import torch

        if env["device"] != "cuda":
            raise RuntimeError("Sélectionnez un accélérateur GPU dans Colab.")
        device = env["device"]
        start = time.perf_counter()
        layer = torch.nn.Linear(256, 128).to(device)
        x = torch.randn(64, 256, device=device)
        with torch.autocast(
            "cuda", dtype=torch.bfloat16 if env["bf16"] else torch.float16
        ):
            loss = layer(x).float().square().mean()
        loss.backward()
        torch.cuda.synchronize()
        dump(
            report,
            dict(
                hardware=env,
                smoke_ms=(time.perf_counter() - start) * 1000,
                loss=loss.item(),
                versions=versions(),
            ),
        )
        return report
    if stage == 1:
        from research.public_data import import_public
        from research.assemble import assemble

        sources = home / "sources"
        syn = generate(
            sources / f"ma-{c['count']}-{c['seed']}-{int(c['arabic'])}",
            c["count"],
            c["seed"],
            c["arabic"],
        )
        inputs = [syn]
        if c["include_cord"]:
            cord = sources / "cord-v2"
            if not cord.exists():
                import_public("cord", cord, download=True)
            inputs.append(cord)
        for source in ("sroie", "funsd"):
            if c.get(source):
                path = sources / (source + "-" + c["dataset"])
                if not path.exists():
                    import_public(
                        source,
                        path,
                        input_dir=c[source],
                        groups_csv=c.get(source + "_groups"),
                    )
                inputs.append(path)
        if not ds.exists():
            assemble(ds, inputs, decisions_csv=c.get("decisions"))
        provenance = json.loads((ds / "provenance.json").read_text("utf8"))
        if [(str(p.resolve()), digest(p / "pages.jsonl")) for p in inputs] != [
            (i["path"], i["manifest_sha256"]) for i in provenance["inputs"]
        ]:
            raise ValueError(
                "Entrées modifiées. Choisissez un nouvel identifiant DATASET."
            )
        expected_decisions = digest(c["decisions"]) if c.get("decisions") else None
        if provenance["decision_sha256"] != expected_decisions:
            raise ValueError("Versionner les décisions de dédoublonnage.")
        stats = verify(ds)
        dump(ds / "version.json", stats)
        dump(
            report,
            dict(
                **stats,
                cohorts=provenance["counts"],
                exclusions=provenance["exclusions"],
            ),
        )
        return report
    if not (ds / "version.json").is_file():
        raise FileNotFoundError("Exécutez 01 pour créer le jeu de données persistant.")
    sha = digest(ds / "pages.jsonl")
    if sha != json.loads((ds / "provenance.json").read_text("utf8"))["manifest_sha256"]:
        raise ValueError("Manifeste dataset modifié")
    # Keep expensive repeated image reads local to each ephemeral runtime.
    import tempfile

    cache = Path(os.getenv("FINDOC_DATA_CACHE", tempfile.gettempdir())) / (
        "findoc-" + sha[:16]
    )
    if not (cache / ".ready").exists():
        shutil.copytree(ds, cache, dirs_exist_ok=True)
        local_stats = verify(cache)
        if local_stats != json.loads((ds / "version.json").read_text("utf8")):
            raise ValueError("Copie locale incomplète")
        (cache / ".ready").touch()
    ds = cache
    ocr = exp / "ocr"
    ocr_file = ocr / c.get("ocr", "tesseract") / "validation.jsonl"

    def require(path, dependency):
        if not path.is_file():
            raise FileNotFoundError(f"Exécutez {dependency}. Fichier attendu: {path}")
        return path

    if stage in (2, 8):
        from research.ocr_experiment import benchmark

        engines = (
            c.get("engines", ["tesseract", "paddle", "structure"])
            if stage == 2
            else ["vlm"]
        )
        summary = {}
        for engine in engines:
            print(f"[{stage:02}] {engine} · {split}", flush=True)
            device = "gpu:0" if c.get("gpu", True) else "cpu"
            engine_device = "cpu" if engine in ("tesseract", "academic") else device
            metrics = ocr / engine / (split + ".metrics.json")
            pred = ocr / engine / (split + ".jsonl")
            if metrics.exists() and pred.exists():
                old = json.loads(metrics.read_text("utf8"))
                if (
                    old.get("manifest_sha256") == sha
                    and old.get("device") == engine_device
                    and old.get("predictions_sha256") == digest(pred)
                ):
                    summary[engine] = old
                    print("Résultats existants vérifiés et réutilisés.", flush=True)
                    continue
            benchmark(
                ds / "pages.jsonl",
                stage_dir / "smoke",
                engines=[engine],
                device=device,
                split=split,
                limit=1,
            )
            summary[engine] = benchmark(
                ds / "pages.jsonl", ocr, engines=[engine], device=device, split=split
            )[engine]
        dump(report, summary)
    elif stage in (3, 4, 5):
        from research.training import train

        cfg = dict(c["training"], regime=c["regime"])
        if c.get("use_hpo"):
            best = json.loads(
                require(
                    exp / "06" / ("best-" + name + "-" + c["regime"] + ".json"), "06"
                ).read_text("utf8")
            )
            cfg.update(best)
        if name != "donut":
            require(ocr_file, "02")
        model_dir = exp / "models" / c["regime"] / name
        result = train(ds, model_dir, name, ocr_file, cfg)
        register_run(
            model_dir / "export",
            home,
            {**cfg, "model": name, "dataset": sha},
            result,
        )
        dump(report, result)
    elif stage == 6:
        import optuna
        import torch
        from research.training import train

        name = c["hpo_model"]
        if name != "donut":
            require(ocr_file, "02")
        trials = c["trials"]
        # Optuna formats the URL as a template before passing it to SQLite.
        storage = "sqlite:///" + str(stage_dir / "trials.sqlite").replace(
            "{", "{{"
        ).replace("}", "}}")
        study = optuna.create_study(
            direction="maximize",
            storage=storage,
            study_name=name + "-" + c["regime"],
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=c["seed"]),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=2),
        )

        def objective(t):
            cfg = dict(
                lr=t.suggest_float("lr", 1e-5, 9e-5, log=True),
                effective_batch=t.suggest_categorical("effective_batch", [16, 32, 64]),
                decay=t.suggest_float("decay", 0.001, 0.1, log=True),
                epochs=t.suggest_int("epochs", 2, 5),
                warmup=t.suggest_float("warmup", 0.02, 0.14),
                contrast=t.suggest_float("contrast", 0, 0.2),
            )
            if name != "donut":
                cfg.update(
                    dropout=t.suggest_float("dropout", 0.05, 0.2),
                    length=t.suggest_categorical("length", [256, 512]),
                )
            else:
                cfg.update(height=t.suggest_categorical("height", [768, 960]))
            try:
                res = train(
                    ds,
                    stage_dir / f"{name}-{c['regime']}-trial-{t.number}",
                    name,
                    ocr_file,
                    dict(
                        cfg,
                        regime=c["regime"],
                        limit_train=c["trial_pages"],
                        limit_validation=c["trial_validation"],
                        seed=c["seed"],
                    ),
                    t,
                )
                return res["f1"] or 0.0
            finally:
                gc.collect()
                torch.cuda.empty_cache()

        remaining = max(
            0,
            trials
            - len([t for t in study.trials if t.state.name in ("COMPLETE", "PRUNED")]),
        )
        if remaining:
            study.optimize(
                objective,
                n_trials=remaining,
                timeout=c["budget_minutes"] * 60,
                gc_after_trial=True,
            )
        if not any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
            raise RuntimeError(
                "Optuna n’a terminé aucun essai. Augmentez le budget ou consultez le journal."
            )
        best = study.best_params
        dump(stage_dir / ("best-" + name + "-" + c["regime"] + ".json"), best)
        dump(
            report,
            dict(
                model=name,
                validation_f1=study.best_value,
                config=best,
                trials=len(study.trials),
            ),
        )
    elif stage == 7:
        from research.anomaly import experiment

        result = experiment(
            ds, stage_dir / "anomaly", epochs=c["epochs"], final=split == "test"
        )
        register_run(
            stage_dir / "anomaly" / "export",
            home,
            dict(model="anomaly", dataset=sha),
            result[split]["autoencoder"],
        )
        dump(report, result)
    elif stage == 9:
        import torch
        from findoc.models import load_model
        from research.training import predict

        files = {}
        for engine in c["compare_engines"]:
            files[engine] = require(
                ocr / engine / (split + ".jsonl"), "02 ou 08 avec la même partition"
            )
        for mode, path in c.get("routing_policies", {}).items():
            from research.routing import benchmark

            policy = json.loads(Path(path).read_text("utf8"))
            files["router-" + mode] = benchmark(
                ds, policy, mode, split, stage_dir / (mode + "-" + split + ".jsonl")
            )
        for regime in c["compare_regimes"]:
            for model in c["compare_models"]:
                package = exp / "models" / regime / model / "export"
                require(package / "manifest.json", "03–05")
                meta = validate_bundle(package)["metadata"]
                if meta["dataset_sha256"] != sha:
                    raise ValueError("Version du modèle différente du jeu courant")
                label = model + "-" + regime
                if split == "validation":
                    files[label] = package / "validation.jsonl"
                    continue
                output = stage_dir / (label + "-test.jsonl")
                engine_ocr = ocr / c.get("ocr", "tesseract") / "test.jsonl"
                if model != "donut":
                    require(engine_ocr, "02 sur test après gel")
                p, m = load_model(
                    str(package / "model"),
                    "donut" if model == "donut" else "layout",
                    env["device"],
                )
                predict(
                    ds,
                    [r for r in rows(ds) if r["split"] == split],
                    p,
                    m,
                    model,
                    env["device"],
                    engine_ocr,
                    output,
                    split,
                    meta["cfg"].get("length", 512),
                    digest(package / "model" / "model.safetensors"),
                )
                files[label] = output
                del p, m
                load_model.cache_clear()
                gc.collect()
                torch.cuda.empty_cache()
        result = compare(ds / "pages.jsonl", files, split, stage_dir / split)
        if split == "validation":
            ref = [r for r in rows(ds) if r["split"] == split]
            dump(
                stage_dir / "calibration.json",
                {n: fit_calibration(ref, load_lines(f)) for n, f in files.items()},
            )
            if c.get("rag_benchmark"):
                from huggingface_hub import HfApi, snapshot_download
                from research.retrieval_experiment import benchmark as rag_benchmark

                def snapshot(identifier):
                    target = home / "retrieval-models" / identifier.replace("/", "--")
                    revision_file = target / "revision.txt"
                    revision = (
                        revision_file.read_text("utf8")
                        if revision_file.exists()
                        else HfApi().model_info(identifier).sha
                    )
                    snapshot_download(
                        identifier,
                        revision=revision,
                        local_dir=target,
                        allow_patterns=[
                            "*.json",
                            "*.txt",
                            "*.model",
                            "*.safetensors",
                            "*.bpe",
                            "*.vocab",
                            "*.md",
                        ],
                    )
                    revision_file.write_text(revision, encoding="utf8")
                    return target

                models = [snapshot(model) for model in c.get("rag_models", [])]
                reranker = snapshot(c["reranker"]) if c.get("reranker") else None
                result["retrieval"] = rag_benchmark(
                    ds,
                    require(ocr_file, "02"),
                    stage_dir / "retrieval",
                    models,
                    reranker,
                )
        dump(report, result)
    elif stage == 10:
        from research.optimize import optimize

        model = c["selected_model"]
        regime = c["regime"]
        comparison = json.loads(
            require(exp / "09" / "validation" / "comparison.json", "09").read_text(
                "utf8"
            )
        )
        if model + "-" + regime not in comparison["models"]:
            raise ValueError("Modèle absent de la comparaison")
        bundle = exp / "models" / regime / model / "export"
        result = optimize(
            ds,
            bundle,
            require(ocr / c.get("ocr", "tesseract") / (split + ".jsonl"), "02"),
            stage_dir / (model + "-" + split),
            split,
        )
        dump(report, result)
    else:
        raise ValueError(stage)
    return report


def register_run(bundle, home, params, metrics):
    idfile = bundle.parent / "mlflow.json"
    fingerprint = digest(bundle / "manifest.json")
    if (
        idfile.exists()
        and json.loads(idfile.read_text("utf8"))["sha256"] == fingerprint
    ):
        return
    import mlflow

    uri = "sqlite:///" + str(home / "tracking.sqlite")
    mlflow.set_tracking_uri(uri)
    if not mlflow.get_experiment_by_name("FinDoc-AI"):
        mlflow.create_experiment(
            "FinDoc-AI", artifact_location=(home / "mlflow-artifacts").as_uri()
        )
    run_id = track(bundle, uri, params, metrics)
    dump(idfile, dict(run_id=run_id, sha256=fingerprint))


if __name__ == "__main__":
    print(run(int(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text("utf8"))))
