import io
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from findoc import store
from findoc.core import extract_fields, validate, money
from findoc.models import parse_generated
from findoc.retrieval import ask
from research.artifacts import seal, validate_bundle
from research.evaluate import fit_calibration

TEXT = "Supplier : Atlas SARL\nCustomer : Buyer\nInvoice No : MA-42\nInvoice date : 2024-10-02\nCurrency : MAD\nSubtotal : 100.00\nVAT : 20.00\nGrand total : 120.00\nPayment terms : 30 days"


def pdf_bytes():
    # A self-contained native text-layer PDF. Offsets are computed from actual bytes.
    output = io.BytesIO()
    output.write(b"%PDF-1.4\n")
    offsets = [0]
    stream = (
        "BT /F 13 Tf 45 700 Td 23 TL "
        + " T* ".join("(" + line + ") Tj" for line in TEXT.splitlines())
        + " ET"
    )
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources << /Font << /F 4 0 R >> >> /Contents 5 0 R >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
    ]
    for i, obj in enumerate(objs, 1):
        offsets.append(output.tell())
        output.write(f"{i} 0 obj\n{obj}\nendobj\n".encode())
    start = output.tell()
    output.write(b"xref\n0 6\n0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.write(f"{offset:010d} 00000 n \n".encode())
    output.write(
        f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    )
    return output.getvalue()


class Workbench(unittest.TestCase):
    def test_accounting(self):
        fields = extract_fields(TEXT)
        self.assertEqual(len(fields), 9)
        self.assertEqual(validate(fields), [])
        self.assertEqual(str(money("1 234,56")), "1234.56")
        for val in ("NaN", "infinity", "1.2.3", "2e7"):
            with self.assertRaises(ValueError):
                money(val)
        self.assertTrue(validate(dict(fields, total="119.95")))
        self.assertEqual(parse_generated('{"total":"10","total":"99"}'), ({}, False))

    def test_review_and_search(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(os.environ, FINDOC_HOME=root),
        ):
            store.initialize()
            b = pdf_bytes()
            with ThreadPoolExecutor(4) as pool:
                ids = list(
                    pool.map(
                        lambda _: store.submit("test.pdf", "balanced", b), range(5)
                    )
                )
            self.assertEqual(len(set(ids)), 1)
            i = ids[0]
            self.assertTrue(store.work_once())
            r = store.one(i)
            self.assertEqual(r["status"], "review", r["error"])
            self.assertEqual(r["result"]["pages"][0]["engine"], "pdf")
            self.assertEqual(r["result"]["fields"]["total"], "120.00")
            self.assertFalse(ask("total des factures en MAD")["citations"])
            self.assertFalse(ask("TVA de la facture MA-42")["citations"])
            store.verify(i, r["result"]["fields"], r["version"])
            with self.assertRaises(RuntimeError):
                store.verify(i, r["result"]["fields"], r["version"])
            self.assertIn("120.00 MAD", ask("total des factures en MAD")["answer"])
            self.assertEqual(ask("TVA de la facture MA-42")["answer"], "20.00 MAD")
            self.assertEqual(ask("Atlas SARL")["citations"][0]["page"], 1)
            j = store.submit("again.pdf", "fast", b)
            store.work_once()
            r = store.one(j)
            store.verify(j, r["result"]["fields"], r["version"])
            self.assertIn("(1 facture(s))", ask("total des factures en MAD")["answer"])

    def test_integrity_and_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "weights"
            f.write_bytes(b"abc")
            seal(tmp)
            validate_bundle(tmp)
            f.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                validate_bundle(tmp)
        with self.assertRaises(ValueError):
            fit_calibration([dict(split="test")], [])

    def test_notebooks_complete(self):
        import ast
        import zipfile

        root = Path(__file__).resolve().parents[1] / "notebooks" / "colab"
        files = sorted(root.glob("*.ipynb"))
        self.assertEqual(len(files), 11)
        from tools.build_colab import COLAB_INTERFACE, environment_setup, install

        for f in files:
            nb = json.loads(f.read_text("utf8"))
            self.assertEqual(nb["nbformat"], 4)
            code = [
                "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
            ]
            stage = int(f.name[:2])
            self.assertEqual(code[1], install(stage).strip())
            for cell in code:
                ast.parse(cell)
        with zipfile.ZipFile(root / "findoc-source.zip") as z:
            self.assertEqual(z.testzip(), None)
            self.assertEqual(
                json.loads(z.read("colab/interface.json")), {"version": COLAB_INTERFACE}
            )
            for stage in range(11):
                setup = z.read(f"colab/setup-{stage:02}.py").decode()
                self.assertEqual(setup, environment_setup(stage))
                ast.parse(setup)
            for name in z.namelist():
                if not name.startswith("colab/"):
                    self.assertEqual(
                        z.read(name), (root.parents[1] / name).read_bytes()
                    )

    def test_paddle_word_box_keyerror_fallback(self):
        from PIL import Image
        from research import paddle_models

        calls = []

        class FakeModel:
            def predict(self, input, **kwargs):
                calls.append(kwargs)
                if kwargs.get("return_word_box"):
                    raise KeyError("text_word_region")
                return [{"rec_texts": [], "rec_scores": [], "rec_boxes": []}]

        img = Image.new("RGB", (64, 64), "white")
        with patch.object(paddle_models, "_pipeline", return_value=FakeModel()):
            res = paddle_models.read_paddle(img, language="en", device="cpu")
        self.assertEqual(calls, [{"return_word_box": True}, {"return_word_box": False}])
        self.assertEqual(res["words"], [])
        self.assertEqual(res["text"], "")

    def test_ocr_resume_ignores_partial_trailing_record(self):
        from research.ocr_experiment import _resume_partial

        identity = {"manifest": "example"}
        summary = dict(
            char_edits=0,
            chars=1,
            word_edits=0,
            word_count=1,
            field_matches={},
            latency_ms=1,
            source="fixture",
            language="en",
            peak_ram_mb=1,
            peak_vram_mb=None,
        )
        records = [({"doc_id": str(i), "page": 1}, None) for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial.jsonl"
            first = (
                json.dumps(
                    dict(records[0][0], resume_identity=identity, **summary)
                ).encode()
                + b"\n"
            )
            path.write_bytes(first + b'{"doc_id":')
            self.assertEqual(_resume_partial(path, records, identity), [summary])
            self.assertEqual(path.read_bytes(), first)
            self.assertEqual(_resume_partial(path, records, {"manifest": "other"}), [])
            self.assertEqual(path.read_bytes(), b"")

    def test_colab_launcher_accepts_a_compatible_archive_update(self):
        import hashlib
        import io
        import shutil
        import subprocess
        import sys
        import zipfile
        from tools.build_colab import COLAB_INTERFACE, install

        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            env = dict(
                HOME=home,
                CONFIG={},
                Path=Path,
                json=json,
                os=os,
                io=io,
                hashlib=hashlib,
                zipfile=zipfile,
                shutil=shutil,
                subprocess=subprocess,
                sys=sys,
                content_dir=home,
            )
            launcher = install(4).replace("Path('/content')", "content_dir")
            prior_dir = Path.cwd()
            try:
                for revision in (1, 2):
                    with zipfile.ZipFile(home / "findoc-source.zip", "w") as archive:
                        archive.writestr(
                            "colab/interface.json",
                            json.dumps({"version": COLAB_INTERFACE}),
                        )
                        archive.writestr(
                            "colab/setup-04.py", f"loaded_revision = {revision}"
                        )
                    exec(launcher, env)
                    self.assertEqual(env["loaded_revision"], revision)
                env["CONFIG"]["source_sha256"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "épinglée"):
                    exec(launcher, env)
            finally:
                os.chdir(prior_dir)


if __name__ == "__main__":
    unittest.main()
