import json
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from research.data import digest, dump


def seal(directory, metadata_extra=None):
    root = Path(directory)
    files = {
        p.relative_to(root).as_posix(): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != root / "manifest.json"
    }
    dump(
        root / "manifest.json",
        dict(schema=1, files=files, metadata=metadata_extra or {}),
    )
    return root


def validate_bundle(directory):
    root = Path(directory).resolve()
    manifest = json.loads((root / "manifest.json").read_text("utf8"))
    if manifest.get("schema") != 1 or not manifest.get("files"):
        raise ValueError("Manifeste incomplet")
    actual = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p != root / "manifest.json"
    }
    if actual != set(manifest["files"]):
        raise ValueError("Inventaire de fichiers incohérent")
    for name, sha in manifest["files"].items():
        p = (root / name).resolve()
        if not p.is_relative_to(root) or digest(p) != sha:
            raise ValueError(f"Intégrité invalide: {name}")
    return manifest


def versions():
    return dict(
        python=sys.version,
        platform=platform.platform(),
        packages={
            d.metadata["Name"]: d.version
            for d in metadata.distributions()
            if d.metadata["Name"]
        },
    )


def hardware():
    try:
        import torch
    except ImportError:
        return dict(device="cpu", python=sys.version)
    if not torch.cuda.is_available():
        return dict(device="cpu", torch=torch.__version__)
    free, total = torch.cuda.mem_get_info()
    return dict(
        device="cuda",
        gpu=torch.cuda.get_device_name(),
        free_gib=free / 2**30,
        total_gib=total / 2**30,
        bf16=torch.cuda.is_bf16_supported(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
    )


def gpu_sample():
    try:
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def track(run_dir, tracking, params, metrics):
    import mlflow

    mlflow.set_tracking_uri(tracking)
    mlflow.set_experiment("FinDoc-AI")
    with mlflow.start_run(run_name=Path(run_dir).name) as run:
        mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
        mlflow.log_metrics(
            {k: float(v) for k, v in metrics.items() if type(v) in (int, float)}
        )
        mlflow.log_artifacts(str(run_dir), artifact_path="bundle")
        return run.info.run_id
