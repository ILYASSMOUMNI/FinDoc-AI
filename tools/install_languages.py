"""Install the application's optional multilingual Tesseract data, without changing Windows."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REVISION = "87416418657359cb625c412a48b6e1d6d41c29bd"
LANGUAGES = ("eng", "fra", "ara", "osd")
EXPECTED = {
    "eng": "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2",
    "fra": "ced037562e8c80c13122dece28dd477d399af80911a28791a66a63ac1e3445ca",
    "ara": "e3206d3dc87fd50c24a0fb9f01838615911d25168f4e64415244b67d2bb3e729",
    "osd": "9cf5d576fcc47564f11265841e5ca839001e7e6f38ff7f7aacf46d15a96b00ff",
}


def install(target):
    target.mkdir(parents=True, exist_ok=True)
    receipt = target / "languages.json"
    previous = json.loads(receipt.read_text("utf8")) if receipt.exists() else {}
    hashes = {}
    for lang in LANGUAGES:
        name = lang + ".traineddata"
        path = target / name
        if previous.get("revision") == REVISION and path.is_file():
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if sha == EXPECTED[lang]:
                hashes[name] = sha
                continue
        url = f"https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/{REVISION}/{name}"
        tmp = path.with_suffix(".partial")
        with urlopen(url, timeout=60) as response, tmp.open("wb") as stream:
            while block := response.read(1 << 20):
                stream.write(block)
        hashes[name] = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if hashes[name] != EXPECTED[lang]:
            raise ValueError(f"Empreinte incorrecte pour {name}")
        tmp.replace(path)
    receipt.write_text(
        json.dumps(
            dict(
                revision=REVISION,
                sha256=hashes,
                source="tesseract-ocr/tessdata_fast",
                license="Apache-2.0",
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    print(receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("target", nargs="?", type=Path, default=Path(".runtime/tessdata"))
    install(p.parse_args().target)
