"""Install the CPU INT8 export from Colab notebook 10 for local evaluation."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from PIL import Image

from findoc.models import infer, load_model
from findoc.store import root
from research.data import digest

GRAPH = "layout-int8.onnx"
PROCESSOR_FILES = (
    "config.json",
    "merges.txt",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


def install_int8(source, app_dir):
    source, app_dir = Path(source).resolve(), Path(app_dir).resolve()
    manifest = json.loads((source / "manifest.json").read_text("utf8"))
    model = manifest.get("metadata", {}).get("source_model")
    if manifest.get("schema") != 1 or model not in {"layout-base", "layout-large"}:
        raise ValueError("Export LayoutLMv3 du carnet 10 attendu.")
    files = [GRAPH, *(f"processor/{name}" for name in PROCESSOR_FILES)]
    hashes = manifest["files"]
    for name in files:
        path = (source / name).resolve()
        if (
            not path.is_relative_to(source)
            or not path.is_file()
            or digest(path) != hashes.get(name)
        ):
            raise ValueError(f"Fichier absent ou empreinte incorrecte · {name}")
    name = f"{model}-int8"
    models = app_dir / "models"
    models.mkdir(parents=True, exist_ok=True)
    fingerprint = digest(source / "manifest.json")
    target = models / f"{name}-{fingerprint[:12]}"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=models) as tmp:
            stage = Path(tmp) / "stage"
            (stage / "processor").mkdir(parents=True)
            for file in files:
                dest = stage / file
                shutil.copy2(source / file, dest)
                if digest(dest) != hashes[file]:
                    raise ValueError(f"Fichier modifié pendant la copie · {file}")
            shutil.copy2(source / "manifest.json", stage / "manifest.json")
            stage.rename(target)
    else:
        for file in files:
            if digest(target / file) != hashes[file]:
                raise ValueError(
                    f"Empreinte de l’installation existante incorrecte · {file}"
                )

    # Exercise the installed graph with the same tokenizer and inference path as the app.
    evidence = dict(
        words=["Total", "120.00"], boxes=[[30, 80, 200, 150], [220, 80, 400, 150]]
    )
    try:
        infer(
            target,
            "layout-int8",
            Image.new("RGB", (256, 256), "white"),
            evidence,
            device="cpu",
        )
    finally:
        load_model.cache_clear()

    policy_path = app_dir / "model-policy.json"
    policy = json.loads(policy_path.read_text("utf8")) if policy_path.exists() else {}
    high = policy.setdefault("modes", {}).setdefault("high", {})
    high["secondary"] = {"kind": "layout-int8", "name": name, "path": str(target)}
    policy["local_int8"] = {
        "source_manifest_sha256": fingerprint,
        "status": "evaluation",
    }
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf8", dir=app_dir, delete=False
    ) as temp:
        temp_path = Path(temp.name)
        json.dump(policy, temp, indent=2, ensure_ascii=False)
    try:
        temp_path.replace(policy_path)
    finally:
        temp_path.unlink(missing_ok=True)
    return policy_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "export",
        type=Path,
        help="Dossier contenant layout-int8.onnx, manifest.json et processor/",
    )
    args = parser.parse_args()
    policy = install_int8(args.export, root())
    print(
        f"Modèle vérifié et activé en Haute précision pour évaluation locale · {policy}"
    )


if __name__ == "__main__":
    main()
