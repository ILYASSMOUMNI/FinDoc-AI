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


def pdf_bytes(text=TEXT):
    # A self-contained native text-layer PDF. Offsets are computed from actual bytes.
    output = io.BytesIO()
    output.write(b"%PDF-1.4\n")
    offsets = [0]
    stream = (
        "BT /F 13 Tf 45 700 Td 23 TL "
        + " T* ".join("(" + line + ") Tj" for line in text.splitlines())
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
    def test_disagreements_and_evidence(self):
        from findoc.pipeline import correct_disagreement, locate_field

        fields = dict(subtotal="100", vat="20", total="128")
        sources = {}
        options = {"total": [dict(value="120", engine="layout", page=1)]}
        correct_disagreement(fields, sources, options)
        self.assertEqual(fields["total"], "120.00")
        self.assertEqual(sources["total"]["original_value"], "128")
        fields["total"] = "128"
        options["vat"] = [dict(value="28", engine="layout", page=1)]
        correct_disagreement(fields, sources, options)
        self.assertEqual(fields["total"], "128")
        page = dict(words=["Atlas", "SARL"], boxes=[[2, 10, 50, 20], [55, 10, 85, 20]])
        self.assertEqual(locate_field(page, "supplier", "Atlas SARL"), [2, 10, 85, 20])

    def test_paddle_vl_local(self):
        from findoc.pipeline import process
        from findoc.paddle_vl import ENGINE, transcript
        from PIL import Image

        self.assertEqual(
            transcript("Total   : 120.00\r\n"),
            "Total : 120.00",
        )
        with self.assertRaises(ValueError):
            transcript("  \n")

        img = Image.new("RGB", (100, 100))
        ocr = dict(
            engine="tesseract",
            text=TEXT.replace("Atlas", "At1as"),
            words=[],
            boxes=[],
            scores=[95],
            orientation=0,
        )
        with (
            patch("findoc.pipeline.page_input", return_value=[(img, None)]),
            patch("findoc.pipeline.recognize", return_value=(img, ocr)),
            patch("findoc.paddle_vl.read", return_value=TEXT) as read,
        ):
            result = process("test.png", "paddle-vl", {})
            self.assertEqual(result["sources"]["supplier"]["engine"], ENGINE)
            self.assertEqual(result["fields"]["supplier"], "Atlas SARL")
            self.assertEqual(
                result["disagreements"]["supplier"][0]["value"], "At1as SARL"
            )
            self.assertEqual(result["pages"][0]["models_run"], [ENGINE])
            self.assertEqual(result["pages"][0]["scores"], [])
            self.assertEqual(ocr["engine"], "tesseract")
            read.side_effect = RuntimeError("unavailable")
            result = process("test.png", "paddle-vl", {})
            self.assertEqual(result["pages"][0]["engine"], "tesseract")
            self.assertTrue(
                any("prend le relais" in issue for issue in result["issues"])
            )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("findoc.paddle_vl.read") as read,
        ):
            path = Path(tmp) / "invoice.pdf"
            path.write_bytes(pdf_bytes())
            result = process(path, "paddle-vl", {})
            read.assert_not_called()
            self.assertEqual(result["pages"][0]["engine"], "pdf")

    def test_vl_cache_is_pixel_specific(self):
        from PIL import Image

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, FINDOC_HOME=tmp),
            patch("findoc.paddle_vl.read", side_effect=[RuntimeError(), TEXT, "Autre"]),
        ):
            store.initialize()
            image = Image.new("RGB", (12, 12))
            with self.assertRaises(RuntimeError):
                store.cached_vl(image)
            self.assertEqual(store.cached_vl(image), (TEXT, False))
            self.assertEqual(store.cached_vl(image.copy()), (TEXT, True))
            image.putpixel((0, 0), (255, 255, 255))
            self.assertEqual(store.cached_vl(image), ("Autre", False))

    def test_vl_reuses_worker_and_rejects_truncated_text(self):
        from findoc.paddle_vl import Worker
        from PIL import Image
        from unittest.mock import Mock

        worker = Worker()
        proc = Mock()
        proc.poll.return_value = None
        img = Image.new("RGB", (12, 12))
        complete = {
            "choices": [{"finish_reason": "stop", "message": {"content": TEXT}}]
        }
        partial = {
            "choices": [{"finish_reason": "length", "message": {"content": "Total"}}]
        }
        with (
            patch.object(
                worker, "_start", side_effect=lambda: setattr(worker, "proc", proc)
            ) as start,
            patch.object(
                worker, "_request", side_effect=[complete, complete, partial]
            ) as request,
        ):
            worker.run()
            self.assertEqual(worker.run(img), TEXT)
            self.assertFalse(request.call_args.args[0]["cache_prompt"])
            with self.assertRaises(ValueError):
                worker.run(img)
            start.assert_called_once()
            proc.kill.assert_called_once()
            self.assertFalse(worker.ready)

    def test_join_numbered_images(self):
        from PIL import Image
        from findoc.pipeline import invoice_part

        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(os.environ, FINDOC_HOME=root),
        ):
            store.initialize()
            for position in [2, 1]:
                content = io.BytesIO()
                Image.new("RGB", (60, 60), (position, 0, 0)).save(content, "PNG")
                doc_id = store.submit(f"{position}.png", "fast", content.getvalue())
                pages = [dict(engine="tesseract", page=1, text=f"INVOICE {position}/2")]
                fields = dict(invoice_number="X42", supplier="Test")
                draft = dict(
                    fields=fields,
                    pages=pages,
                    part=invoice_part(fields, pages),
                    issues=[],
                    sources={},
                )
                with patch("findoc.pipeline.process", return_value=draft):
                    self.assertTrue(store.work_once())
            group = store.one(doc_id)["group"]
            self.assertTrue(store.original(group["id"]).startswith(b"%PDF-"))
            with self.assertRaisesRegex(ValueError, "regroupée"):
                store.verify(
                    doc_id,
                    {"total": "1", "currency": "MAD"},
                    store.one(doc_id)["version"],
                )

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
            store.reprocess(i, r["version"])
            with self.assertRaises(RuntimeError):
                store.reprocess(i, r["version"])
            self.assertTrue(store.work_once())
            r = store.one(i)
            with store.db() as conn:
                self.assertEqual(
                    conn.execute(
                        "SELECT count(*) FROM pages WHERE doc_id=?", (i,)
                    ).fetchone()[0],
                    1,
                )
            store.verify(i, r["result"]["fields"], r["version"])
            with self.assertRaises(RuntimeError):
                store.verify(i, r["result"]["fields"], r["version"])
            with self.assertRaises(RuntimeError):
                store.reprocess(i, store.one(i)["version"])
            self.assertIn("120.00 MAD", ask("total des factures en MAD")["answer"])
            self.assertEqual(ask("TVA de la facture MA-42")["answer"], "20.00 MAD")
            self.assertEqual(ask("Atlas SARL")["citations"][0]["page"], 1)
            j = store.submit("again.pdf", "fast", b)
            store.work_once()
            r = store.one(j)
            store.verify(j, r["result"]["fields"], r["version"])
            self.assertIn("(1 facture(s))", ask("total des factures en MAD")["answer"])

    def test_invoice_with_optional_fields_missing(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(os.environ, FINDOC_HOME=root),
        ):
            store.initialize()
            data = pdf_bytes("Invoice No : MA-51\nGrand total : 120.00\nCurrency : MAD")
            i = store.submit("facture-simple.pdf", "fast", data)
            self.assertTrue(store.work_once())
            doc = store.one(i)
            self.assertEqual(doc["status"], "review", doc["error"])
            fields = {"invoice_number": "MA-51", "total": "120.00", "currency": "MAD"}
            self.assertEqual(doc["result"]["fields"], fields)
            self.assertFalse(
                any("Champ manquant" in s for s in doc["result"]["issues"])
            )
            for edits, message in (
                ({"currency": ""}, "Devise à renseigner"),
                ({"total": ""}, "Total TTC à renseigner"),
                ({"date": "inconnue"}, "Date invalide"),
                ({"subtotal": "100.00", "vat": "10.00"}, "Le total TTC diffère"),
            ):
                with self.assertRaisesRegex(ValueError, message):
                    store.verify(i, fields | edits, doc["version"])
            store.verify(i, fields, doc["version"])
            self.assertEqual(store.one(i)["result"]["fields"], fields)
            self.assertEqual(ask("Total de la facture MA-51")["answer"], "120.00 MAD")
            vat = ask("TVA de la facture MA-51")
            self.assertIn("absent de la fiche", vat["answer"])
            self.assertEqual(vat["citations"][0]["id"], i)
            self.assertIn("120.00 MAD", ask("total des factures en MAD")["answer"])
            minimal = {"total": "120.00", "currency": "MAD"}
            store.verify(i, minimal, store.one(i)["version"])
            self.assertEqual(store.one(i)["result"]["fields"], minimal)

            other = store.submit(
                "programme.pdf", "fast", pdf_bytes("Atelier botanique")
            )
            self.assertTrue(store.work_once())
            self.assertEqual(store.one(other)["result"]["fields"], {})
            self.assertEqual(ask("Atelier botanique")["citations"][0]["id"], other)
            from findoc.statement_qa import options

            self.assertEqual({doc["id"] for doc in options()}, {i, other})
            self.assertIn(
                "Atelier botanique",
                ask("Résume ce document", filters={"id": other})["answer"],
            )
            self.assertIn(
                "120.00", ask("Résume ce document", filters={"id": i})["answer"]
            )

    def test_invoice_completion(self):
        from urllib.error import HTTPError

        from findoc.invoice_completion import calculated_amount, complete, groq_key

        with tempfile.TemporaryDirectory() as root:
            env_file = Path(root) / ".env"
            with (
                patch("findoc.invoice_completion.ENV_FILE", env_file),
                patch.dict(os.environ, GROQ_API_KEY="test-environment-key"),
            ):
                self.assertEqual(groq_key(), "test-environment-key")
                env_file.write_text(
                    'GROQ_API_KEY="test-file-key"\n', encoding="utf-8-sig"
                )
                self.assertEqual(groq_key(), "test-file-key")
                with patch(
                    "findoc.invoice_completion.urlopen",
                    side_effect=HTTPError(
                        "https://api.groq.com", 401, "Unauthorized", {}, None
                    ),
                ):
                    result = complete({}, [{"page": 1, "text": "Invoice"}], True)
                self.assertIn("clé API", result["warning"])
                self.assertNotIn("test-file-key", result["warning"])

        self.assertEqual(
            calculated_amount({"total": "12.00", "subtotal": "12.00"})["vat"]["value"],
            "0.00",
        )
        self.assertEqual(calculated_amount({"total": "10.00", "subtotal": "12.00"}), {})
        fields = {"subtotal": "100.15", "currency": "MAD"}
        pages = [
            {
                "page": 3,
                "text": "Fournisseur : Atlas SARL\nTaxe appliquée : 20.03\nTVA 20%",
            }
        ]
        mock_completion = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "supplier": {"line": 0, "value": "Atlas SARL"},
                                "vat": {"line": 1, "value": "20.03"},
                                "total": {"line": 2, "value": "20"},
                                "currency": {"line": 0, "value": "EUR"},
                                "invoice_number": {"line": 0, "value": "MA-51"},
                            }
                        )
                    }
                }
            ]
        }
        with (
            patch.dict(os.environ, GROQ_API_KEY="dummy"),
            patch(
                "findoc.invoice_completion.urlopen",
                return_value=io.BytesIO(json.dumps(mock_completion).encode()),
            ) as request,
        ):
            self.assertEqual(complete(fields, pages, False)["suggestions"], {})
            request.assert_not_called()
            result = complete(fields, pages, True)
            request.assert_called_once()
            self.assertEqual(
                request.call_args.args[0].get_header("User-agent"), "FinDoc-AI/0.1"
            )
        self.assertEqual(
            result["suggestions"],
            {
                "supplier": {"value": "Atlas SARL", "page": 3, "engine": "Groq"},
                "vat": {"value": "20.03", "page": 3, "engine": "Groq"},
                "total": {"value": "120.18", "formula": "HT + TVA"},
            },
        )
        self.assertIn("Groq n’a pas pu confirmer", result["diagnosis"])
        self.assertIn("numéro de facture", result["diagnosis"])
        self.assertNotIn("total TTC", result["diagnosis"])
        with patch("findoc.invoice_completion.urlopen") as request:
            result = complete({}, [{"page": 1, "text": "  "}], True)
            request.assert_not_called()
            self.assertIn("Aucun texte source exploitable", result["diagnosis"])
        result = complete({"subtotal": "100.15"}, pages, False)
        self.assertIn("base taxable", result["diagnosis"])
        self.assertIn("Pour calculer le total TTC", result["diagnosis"])
        table = "Item Qty Price VAT % Amount\nDelivery 1 12.00 10 12.00\nSupplies 2 5.25 20 10.50"
        first = {"page": 1, "text": "INVOICE 1/2\n" + table}
        result = complete({}, [first], False)
        self.assertFalse(result["suggestions"])
        self.assertIn("Page(s) manquante(s) · 2", result["diagnosis"])
        self.assertIn("TTC 25.80", result["diagnosis"])
        second = {"page": 2, "text": "INVOICE 2/2\n" + table}
        result = complete({}, [first, second], False)
        self.assertEqual(
            {k: v["value"] for k, v in result["suggestions"].items()},
            {
                "subtotal": "45.00",
                "vat": "6.60",
                "total": "51.60",
            },
        )
        result = complete({"total": "55.00"}, [first, second], False)
        self.assertFalse(result["suggestions"])
        self.assertIn("diffère des montants", result["diagnosis"])
        result = complete(
            {"subtotal": "45.00", "vat": "6.60", "total": "55.00"},
            [first, second],
            False,
        )
        self.assertEqual(result["suggestions"]["total"]["value"], "51.60")
        self.assertEqual(result["suggestions"]["total"]["original_value"], "55.00")
        prices = [{"page": 1, "text": "Prix : 200\nPrix : 100"}]
        self.assertEqual(
            complete({}, prices, False)["suggestions"]["total"]["value"], "300.00"
        )
        self.assertFalse(
            complete(
                {}, [{"page": 1, "text": prices[0]["text"] + "\nRemise : 10"}], False
            )["suggestions"]
        )
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(os.environ, FINDOC_HOME=root),
        ):
            store.initialize()
            doc_id = store.submit(
                "invoice.pdf",
                "fast",
                pdf_bytes(TEXT.replace("Grand total : 120.00\n", "")),
            )
            self.assertTrue(store.work_once())
            doc = store.one(doc_id)
            self.assertEqual(doc["status"], "review", doc["error"])
            self.assertEqual(doc["result"]["fields"]["total"], "120.00")
            self.assertEqual(doc["result"]["sources"]["total"]["formula"], "HT + TVA")
            doc_id = store.submit(
                "prices.pdf",
                "fast",
                pdf_bytes(
                    "Invoice document\nCurrency : MAD\nPrix : 200\nPrix : 100\nGrand total : 355.00"
                ),
            )
            self.assertTrue(store.work_once())
            draft = store.one(doc_id)["result"]
            self.assertEqual(draft["fields"]["total"], "300.00")
            self.assertEqual(draft["sources"]["total"]["original_value"], "355.00")

    def test_original_before_extraction(self):
        from types import SimpleNamespace

        from PIL import Image
        from findoc.server import Handler

        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(os.environ, FINDOC_HOME=root),
        ):
            store.initialize()
            image = io.BytesIO()
            Image.new("RGB", (20, 20), "white").save(image, format="TIFF")
            for content, media in (
                (pdf_bytes(), "application/pdf"),
                (image.getvalue(), "image/tiff"),
            ):
                doc_id = store.submit("upload", "fast", content)
                doc = store.one(doc_id)
                self.assertEqual(doc["status"], "queued")
                self.assertEqual(doc["media_type"], media)
                handler = Handler.__new__(Handler)
                handler.command = "GET"
                handler.headers = {"Host": "localhost"}
                handler.server = SimpleNamespace(
                    allowed_hosts={"localhost"}, token=None
                )
                handler.path = f"/api/documents/{doc_id}/source"
                with patch.object(handler, "reply") as reply:
                    handler.dispatch()
                    reply.assert_called_once_with(200, content, media)
                handler.path = f"/api/documents/{doc_id}/image-preview"
                with patch.object(handler, "reply") as reply:
                    handler.dispatch()
                    status, data, mime = reply.call_args.args
                self.assertEqual((status, mime), (200, "image/png"))
                with Image.open(io.BytesIO(data)) as preview:
                    if media == "image/tiff":
                        self.assertEqual(preview.size, (20, 20))
                    else:
                        self.assertEqual(reply.call_args.kwargs["page_count"], 1)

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

    def test_statement_periods_review_and_invoice_isolation(self):
        from findoc.statements import export_csv, parse_amount

        pdf = (
            Path(__file__).resolve().parents[1]
            / "findoc/static/etats-financiers-demo.pdf"
        )
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(os.environ, FINDOC_HOME=root),
        ):
            store.initialize()
            doc_id = store.submit(pdf.name, "high", pdf.read_bytes())
            self.assertTrue(store.work_once())
            doc = store.one(doc_id)
            self.assertEqual(doc["status"], "review", doc["error"])
            result = doc["result"]
            self.assertEqual(result["kind"], "financial_statement")
            tables = result["tables"]
            self.assertEqual(
                [t["kind"] for t in tables],
                ["balance_sheet", "income_statement", "cash_flow"],
            )
            self.assertTrue(
                all(
                    t["periods"] == ["2025", "2024"] and t["scale"] == 1000
                    for t in tables
                )
            )
            self.assertEqual([len(t["rows"]) for t in tables], [11, 9, 8])
            answer = ask(
                "Compare le chiffre d’affaires 2025 et 2024", filters={"id": doc_id}
            )
            self.assertIn("100 000,00 MAD (12,82 %)", answer["answer"])
            self.assertIn("extraction à vérifier", answer["answer"])
            self.assertEqual([p["page"] for p in answer["citations"]], [2])
            answer = ask("Calcule la marge nette en 2025", filters={"id": doc_id})
            self.assertIn("5,14 %", answer["answer"])
            answer = ask("Le bilan 2025 est-il équilibré ?", filters={"id": doc_id})
            self.assertIn("600 000,00 MAD", answer["answer"])
            self.assertEqual([p["page"] for p in answer["citations"]], [1])
            answer = ask(
                "Et en 2024 ?",
                [{"role": "user", "content": "What is net income in 2025?"}],
                {"id": doc_id},
            )
            self.assertIn("36 000,00 MAD", answer["answer"])
            cash = next(
                r for r in tables[2]["rows"] if r["label"] == "Produits de cession"
            )
            self.assertEqual(
                cash["cells"],
                [{"amount": None, "raw": "-"}, {"amount": "6.00", "raw": "6,00"}],
            )
            self.assertEqual(parse_amount("(1 234,50)"), "-1234.50")
            changes = [
                dict(
                    currency=t["currency"],
                    scale=t["scale"],
                    periods=t["periods"],
                    rows=[
                        dict(
                            origin=i,
                            label=r["label"],
                            section=r["section"],
                            amounts=[c["amount"] or "" for c in r["cells"]],
                        )
                        for i, r in enumerate(t["rows"])
                    ],
                )
                for t in tables
            ]
            with self.assertRaises(ValueError):
                store.verify(doc_id, {}, doc["version"])
            changes[0]["rows"][0]["amounts"][1] = "291,25"
            store.verify(doc_id, None, doc["version"], changes)
            verified = store.one(doc_id)
            self.assertIn(
                "valeurs vérifiées",
                ask("Résume cet état financier", filters={"id": doc_id})["answer"],
            )
            self.assertEqual(verified["status"], "verified")
            first = verified["result"]["tables"][0]["rows"][0]
            self.assertEqual(first["cells"][1], {"amount": "291.25", "raw": "290,25"})
            self.assertIn(
                "Immobilisations;2024;291.25;MAD;1000",
                export_csv(verified["result"]["tables"]).decode("utf-8-sig"),
            )
            self.assertEqual(ask("nombre de factures")["citations"], [])
            self.assertEqual(store.original(doc_id), pdf.read_bytes())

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
