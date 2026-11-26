"""Generate Moroccan invoices and validate the page-level experiment contract."""

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features
from findoc.core import FIELDS, LABELS, canonical

CAPTIONS = {
    "en": (
        "Supplier",
        "Customer",
        "Invoice No",
        "Invoice date",
        "Currency",
        "Subtotal",
        "VAT",
        "Grand total",
        "Payment terms",
    ),
    "fr": (
        "Fournisseur",
        "Client",
        "Facture N°",
        "Date",
        "Devise",
        "Total HT",
        "TVA",
        "Total TTC",
        "Conditions de paiement",
    ),
    "ar": (
        "المورد",
        "العميل",
        "رقم الفاتورة",
        "تاريخ",
        "العملة",
        "المجموع الفرعي",
        "الضريبة",
        "الإجمالي",
        "شروط الدفع",
    ),
}
NAMES = [
    "Atlas",
    "Rif",
    "Souss",
    "Draa",
    "Loukkos",
    "Ziz",
    "Haouz",
    "Saiss",
    "Tensift",
    "Oum Rabia",
    "Oriental",
    "Chaouia",
]
CITIES = ["Rabat", "Fès", "Tanger", "Oujda", "Agadir", "Meknès", "Casablanca"]
ITEMS = {
    "fr": ["Fournitures", "Entretien", "Impression", "Conseil", "Livraison"],
    "en": ["Supplies", "Maintenance", "Printing", "Consulting", "Delivery"],
    "ar": ["توريد", "صيانة", "طباعة", "استشارة", "نقل"],
}


def dump(path, obj):
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf8"
    )


def rows(root):
    with (Path(root) / "pages.jsonl").open(encoding="utf8") as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=16)
def font(size):
    for name in [
        os.environ.get("FINDOC_FONT"),
        "DejaVuSans.ttf",
        "arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if name:
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                continue
    raise RuntimeError("Installez DejaVu Sans ou définissez FINDOC_FONT.")


def generate(root, count=500, seed=41, arabic=False):
    root = Path(root)
    if (root / "pages.jsonl").exists():
        cfg = json.loads((root / "config.json").read_text("utf8"))
        if cfg != dict(count=count, seed=seed, arabic=arabic, version=3):
            raise ValueError("Choisissez un nouveau dossier pour cette configuration.")
        return root
    if count < 12:
        raise ValueError("Au moins 12 documents pour couvrir les familles de modèles.")
    if arabic and not features.check_feature("raqm"):
        raise RuntimeError("Le rendu arabe requiert Pillow avec libraqm.")
    root.mkdir(parents=True, exist_ok=True)
    (root / "images").mkdir(exist_ok=True)
    manifest = root / "pages.partial"
    with manifest.open("w", encoding="utf8") as out:
        for idx in range(count):
            for row in invoice(root, idx, seed, arabic):
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    dump(root / "config.json", dict(count=count, seed=seed, arabic=arabic, version=3))
    manifest.replace(root / "pages.jsonl")
    return root


def invoice(root, idx, seed, arabic):
    r = random.Random(seed * 1000003 + idx)
    family = idx % 12
    split = "train" if family < 8 else "validation" if family < 10 else "test"
    lang = (
        ("fr", "en", "ar")[idx // 12 % 3]
        if arabic
        else ("fr", "en")[(idx // 12 + family) % 2]
    )
    title = {"fr": "FACTURE", "en": "INVOICE", "ar": "فاتورة"}[lang]
    captions = dict(zip(FIELDS, CAPTIONS[lang]))
    doc = f"ma-{seed}-{idx:06}"
    date_value = date(2021, 1, 1) + timedelta(days=r.randrange(1600))
    entries = [
        (
            r.choice(ITEMS[lang]),
            r.randint(1, 12),
            Decimal(r.randint(250, 80000)) / 100,
            r.choice([0, 10, 20]),
        )
        for _ in range(r.randint(3, 21))
    ]
    cent = Decimal(".01")
    subtotal = sum(q * p for _, q, p, _ in entries)
    vat = sum(
        (q * p * rate / 100).quantize(cent, rounding=ROUND_HALF_UP)
        for _, q, p, rate in entries
    )
    anomaly = r.random() < 0.12
    total = subtotal + vat + (Decimal("53.17") if anomaly else 0)
    supplier = f"{NAMES[family]} {CITIES[r.randrange(len(CITIES))]} SARL"
    raw = dict(
        supplier=supplier,
        customer="Coop " + r.choice(CITIES),
        invoice_number=f"MA-{seed}-{idx:06}",
        date=date_value.strftime(r.choice(["%d/%m/%Y", "%Y-%m-%d", "%d.%m.%Y"])),
        currency="MAD",
        subtotal=f"{subtotal:.2f}",
        vat=f"{vat:.2f}",
        total=f"{total:.2f}",
        payment_terms={"fr": "30 jours", "en": "30 days", "ar": "30 يوما"}[lang],
    )
    if lang == "fr":
        for k in ("subtotal", "vat", "total"):
            raw[k] = raw[k].replace(".", ",")
    chunks = [entries[i : i + 10] for i in range(0, len(entries), 10)]
    for pg, chunk in enumerate(chunks, 1):
        img = Image.new("RGB", (1000, 1280), "white")
        pen = ImageDraw.Draw(img)
        tokens, coords, labels, lines = [], [], [], []
        ink = ["#193648", "#232633", "#223e35", "#402e32"][family % 4]
        rtl = lang == "ar"

        def line(x, y, items, size=24):
            # Draw words individually so ground-truth rectangles follow rendered glyphs.
            cursor = 1000 - x if rtl else x
            texts = []
            for phrase, field in items:
                for j, word in enumerate(phrase.split()):
                    rtlword = rtl and any("\u0600" <= c <= "\u06ff" for c in word)
                    kwargs = {"direction": "rtl"} if rtlword else {}
                    length = pen.textlength(word, font=font(size), **kwargs)
                    pos = (cursor - length if rtl else cursor, y)
                    box = pen.textbbox(pos, word, font=font(size), **kwargs)
                    pen.text(pos, word, font=font(size), fill=ink, **kwargs)
                    cursor += (-1 if rtl else 1) * (length + size * 0.32)
                    tokens.append(word)
                    coords.append(list(box))
                    labels.append(("B-" if j == 0 else "I-") + field if field else "O")
                    texts.append(word)
            lines.append(" ".join(texts))

        margin = 38 + family % 4 * 18
        bar = 10 + 5 * (family // 4)
        pen.rectangle((0, 0, bar, 1280), fill=ink)
        line(margin, 35, [(title, None), (f"{pg}/{len(chunks)}", None)], 43)
        keys = [
            "supplier",
            "customer",
            "invoice_number",
            "date",
            "currency",
            "payment_terms",
        ]
        # Distinct supplier/template families use different field order and column positions.
        keys = keys[family % 6 :] + keys[: family % 6]
        observed = {}
        for n, k in enumerate(keys):
            observed[k] = canonical(k, raw[k])
            line(
                margin + (family // 6) * 28,
                125 + n * 46,
                [(captions[k] + " :", None), (raw[k], k)],
            )
        headings = {
            "fr": ["Désignation", "Qté", "Prix", "TVA %", "Montant"],
            "en": ["Item", "Qty", "Price", "VAT %", "Amount"],
            "ar": ["البند", "الكمية", "السعر", "الضريبة", "المبلغ"],
        }[lang]
        xs = [margin, 375, 490, 670, 800]
        for j, heading in enumerate(headings):
            line(xs[j], 440, [(heading, None)], 21)
        pen.line((40, 480, 958, 480), fill=ink, width=2)
        for n, (item, q, price, rate) in enumerate(chunk):
            y = 490 + n * 43
            if family % 3 == 0 and n % 2 == 0:
                pen.rectangle((30, y - 2, 965, y + 36), fill="#edf1f3")
            for x, cell in zip(
                xs, [item, str(q), f"{price:.2f}", str(rate), f"{q * price:.2f}"]
            ):
                line(x, y, [(cell, None)], 22)
        if pg == len(chunks):
            for n, k in enumerate(("subtotal", "vat", "total")):
                observed[k] = canonical(k, raw[k])
                line(
                    505 if family % 2 else margin,
                    990 + n * 58,
                    [(captions[k] + " :", None), (raw[k], k)],
                    27,
                )
        kind = r.choice(
            ["clean", "clean", "jpeg", "lowres", "shadow", "blur", "rotated"]
        )
        w, h = img.size
        boxes = [
            [max(0, min(1000, round(v * 1000 / d))) for v, d in zip(box, (w, h, w, h))]
            for box in coords
        ]
        if kind == "rotated":
            img = img.transpose(Image.Transpose.ROTATE_270)
            boxes = [[1000 - y2, x1, 1000 - y1, x2] for x1, y1, x2, y2 in boxes]
        elif kind == "shadow":
            arr = np.asarray(img) * np.linspace(0.55, 1, w)[None, :, None]
            img = Image.fromarray(arr.astype("uint8"))
        elif kind == "blur":
            img = img.filter(ImageFilter.GaussianBlur(1.1))
        elif kind == "lowres":
            img = img.resize((w // 2, h // 2), Image.Resampling.LANCZOS)
        path = f"images/{doc}-{pg}.jpg"
        img.save(root / path, quality=35 if kind == "jpeg" else 85)
        yield dict(
            doc_id=doc,
            page=pg,
            image=path,
            words=tokens,
            boxes=boxes,
            labels=labels,
            fields=observed,
            split=split,
            source="synthetic-ma",
            template=f"ma-family-{family}",
            supplier=supplier,
            language=lang,
            reference_text="\n".join(lines),
            group=f"ma-family-{family}",
            degradation=kind,
            anomaly=anomaly,
            supervised_fields=list(FIELDS),
        )


def verify(root):
    root = Path(root).resolve()
    partitions, matches, keys, hashes = {}, Counter(), set(), {}
    h = hashlib.sha256()
    for row in rows(root):
        path = (root / row["image"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Image absente ou externe: {row['image']}")
        split = row["split"]
        if split not in {"train", "validation", "test"}:
            raise ValueError(split)
        key = (row["doc_id"], row["page"])
        if key in keys:
            raise ValueError(f"Page en double {key}")
        keys.add(key)
        assert_alignment(row)
        for column in ("doc_id", "group", "template", "supplier"):
            value = row.get(column)
            if value and value not in ("unknown", "unresolved"):
                k = (column, str(value).casefold().strip())
                if partitions.setdefault(k, split) != split:
                    raise ValueError(f"Fuite {column} entre partitions: {value}")
        sha = digest(path)
        if hashes.setdefault(sha, split) != split:
            raise ValueError(f"Image identique entre partitions: {key}")
        h.update(sha.encode())
        matches[split] += 1
    if not matches:
        raise ValueError("Dataset vide")
    h.update(digest(root / "pages.jsonl").encode())
    return dict(
        version=h.hexdigest(),
        pages=dict(matches),
        documents=len({key[0] for key in keys}),
    )


def assert_alignment(row):
    if not len(row["words"]) == len(row["labels"]) == len(row["boxes"]):
        raise ValueError("Mauvais alignement des mots")
    for label, (x, y, x2, y2) in zip(row["labels"], row["boxes"]):
        if label not in LABELS or not (0 <= x <= x2 <= 1000 and 0 <= y <= y2 <= 1000):
            raise ValueError("Annotation spatiale ou classe invalide")
    if set(row["fields"]) - set(FIELDS):
        raise ValueError("Champ hors schéma")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--count", type=int, default=500)
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--arabic", action="store_true")
    a = p.parse_args()
    generate(a.root, a.count, a.seed, a.arabic)
    print(json.dumps(verify(a.root), indent=2))
