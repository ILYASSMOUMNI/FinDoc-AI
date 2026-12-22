"""Install the official PaddleOCR-VL 1.5 GGUF pair and llama.cpp for Windows x64."""

import hashlib
from pathlib import Path
import shutil
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1] / ".runtime" / "paddle-vl"
BASE = "https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5-GGUF/resolve/cc977c16989848c264d813ec1705cb181b7a21ee/"
FILES = {
    "llama.zip": (
        "https://github.com/ggml-org/llama.cpp/releases/download/b13548/llama-b13548-bin-win-vulkan-x64.zip",
        "3e5fec8ec11e2c36b947a69a4e443574d91bb9da910ba578bf1507acea278827",
    ),
    "PaddleOCR-VL-1.5.gguf": (
        BASE + "PaddleOCR-VL-1.5.gguf",
        "299051d54faa065abc505cc39b8383ea338fd3020c775ea3e0ba514a7022328c",
    ),
    "PaddleOCR-VL-1.5-mmproj.gguf": (
        BASE + "PaddleOCR-VL-1.5-mmproj.gguf",
        "e7f1a72400fba517046f90d964e2fa0f4dac7781ee3b1bc5d2022f5f8cecbd87",
    ),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def install():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in FILES.items():
        target = ROOT / name
        if not target.exists() or digest(target) != sha:
            print("Téléchargement", name, flush=True)
            partial = ROOT / (name + ".part")
            with urlopen(url, timeout=120) as source, partial.open("wb") as dest:
                shutil.copyfileobj(source, dest, length=2**20)
            if digest(partial) != sha:
                raise ValueError(f"Empreinte incorrecte pour {name}")
            partial.replace(target)
        print("Vérifié", name, flush=True)
    with zipfile.ZipFile(ROOT / "llama.zip") as archive:
        archive.extractall(ROOT / "bin")


if __name__ == "__main__":
    install()
