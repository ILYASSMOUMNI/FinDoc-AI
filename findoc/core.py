"""Shared field schema, deterministic extraction and accounting controls."""

import math
import re
import unicodedata
from collections import Counter
from datetime import date, datetime
from decimal import Decimal, InvalidOperation

FIELDS = (
    "supplier",
    "customer",
    "invoice_number",
    "date",
    "currency",
    "subtotal",
    "vat",
    "total",
    "payment_terms",
)
NUMERIC = {"subtotal", "vat", "total"}
LABELS = ["O"] + [prefix + field for field in FIELDS for prefix in ("B-", "I-")]
CURRENCY = {"MAD", "EUR", "USD", "GBP", "CAD", "IDR", "MYR"}
ALIASES = {
    "supplier": r"fournisseur|supplier|vendor|المورد",
    "customer": r"client|customer|bill to|العميل",
    "invoice_number": r"invoice\s*(?:no\.?|number|#)|facture\s*(?:n[°ºo.]?|numéro|#)|رقم الفاتورة",
    "date": r"date(?: de facture)?|invoice date|تاريخ",
    "payment_terms": r"conditions de paiement|payment terms|échéance|شروط الدفع",
    "subtotal": r"montant ht|total ht|subtotal|sous.total|المجموع الفرعي",
    "vat": r"tva|vat|tax amount|الضريبة",
    "total": r"total ttc|grand total|amount due|net à payer|total(?!\s*(?:ht|hors|tax))|الإجمالي",
    "currency": r"devise|currency|العملة",
}


def money(value):
    s = str(value).strip().replace("\u00a0", "").replace("\u202f", "").replace(" ", "")
    if not re.fullmatch(r"[+-]?\d+(?:[.,]\d+)*", s):
        raise ValueError("Montant illisible")
    sep = max(s.rfind(","), s.rfind("."))
    if sep >= 0:
        last = s[sep + 1 :]
        if len(last) in (1, 2):
            integer = s[:sep]
            if s[sep] in integer:
                raise ValueError("Séparateur décimal répété")
            if re.search(r"[.,]", integer) and not re.fullmatch(
                r"[+-]?\d{1,3}([.,])\d{3}(?:\1\d{3})*", integer
            ):
                raise ValueError("Groupement monétaire invalide")
            s = integer.replace(".", "").replace(",", "") + "." + last
        elif re.fullmatch(r"[+-]?\d{1,3}([.,])\d{3}(?:\1\d{3})*", s):
            s = s.replace(".", "").replace(",", "")
        else:
            raise ValueError("Précision monétaire ambiguë")
    try:
        result = Decimal(s)
        if abs(result) >= Decimal("1000000000000"):
            raise ValueError("Montant hors limites")
        return result.quantize(Decimal(".01"))
    except InvalidOperation as exc:
        raise ValueError("Montant invalide") from exc


def canonical(field, value):
    value = str(value).strip()
    if field in NUMERIC:
        return format(money(value), "f")
    if field == "currency":
        return {"DH": "MAD", "DHS": "MAD", "د.م.": "MAD"}.get(
            value.upper(), value.upper()
        )
    if field == "date":
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"):
            try:
                return datetime.strptime(value, fmt).date().isoformat()
            except ValueError:
                continue
    return value


def extract_fields(text):
    fields = {}
    for field, alias in ALIASES.items():
        for line in text.splitlines():
            match = re.match(
                r"^\s*(?:" + alias + r")\s*(?:[:：#|]\s*|\s+)(.+?)\s*$", line, re.I
            )
            if not match:
                continue
            value = match[1].strip()
            if field in NUMERIC:
                value = re.sub(
                    r"\s*(?:MAD|EUR|USD|DHS?|GBP)\s*$", "", value, flags=re.I
                )
                value = re.sub(r"^(?:\(?\d+(?:[,.]\d+)?\s*%\)?\s*[:=]?\s*)", "", value)
            try:
                fields[field] = canonical(field, value)
            except ValueError:
                continue
            break
    if "currency" not in fields:
        codes = set(
            re.findall(r"\b(?:MAD|EUR|USD|GBP|CAD|IDR|MYR|DH|DHS)\b", text.upper())
        )
        if len(codes) == 1:
            fields["currency"] = canonical("currency", codes.pop())
    return fields


def validate(fields, *, check_completeness=False):
    issues = []
    if not fields.get("total"):
        issues.append("Total TTC à renseigner pour vérifier la facture")
    if not fields.get("currency"):
        issues.append("Devise à renseigner pour vérifier la facture")
    if check_completeness:
        issues.extend(
            "Champ non extrait · " + field
            for field in ("supplier", "invoice_number", "date", "subtotal", "vat")
            if not fields.get(field)
        )
    if fields.get("currency") and fields["currency"] not in CURRENCY:
        issues.append("Devise inconnue")
    if fields.get("date"):
        try:
            date.fromisoformat(canonical("date", fields["date"]))
        except ValueError:
            issues.append("Date invalide")
    try:
        amounts = {k: money(fields[k]) for k in NUMERIC if fields.get(k)}
        if any(v < 0 for v in amounts.values()):
            issues.append("Montant négatif à vérifier")
        if NUMERIC == amounts.keys() and abs(
            amounts["subtotal"] + amounts["vat"] - amounts["total"]
        ) > Decimal(".01"):
            issues.append("Le total TTC diffère de HT + TVA")
    except ValueError:
        issues.append("Montant invalide")
    return issues


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


# Small labelled seed corpus for a multinomial naïve Bayes document-type baseline.
CORPUS = {
    "invoice": [
        "facture fournisseur total ht tva client",
        "invoice number supplier subtotal vat amount due",
        "facture numéro échéance conditions de paiement",
        "رقم الفاتورة المورد الضريبة",
    ],
    "receipt": [
        "ticket de caisse merci pour votre visite",
        "receipt cashier tender cash change purchase",
        "reçu caisse articles espèces monnaie",
    ],
    "statement": [
        "relevé bancaire solde débit crédit",
        "bank statement balance account transaction",
        "compte bancaire opérations solde",
    ],
}


def classify(text):
    counts = {k: Counter(words(" ".join(examples))) for k, examples in CORPUS.items()}
    vocab = set().union(*counts.values())
    tokens = [w for w in words(text) if w in vocab]
    if not tokens:
        return "unknown"
    return max(
        counts,
        key=lambda k: sum(
            math.log((counts[k][w] + 1) / (sum(counts[k].values()) + len(vocab)))
            for w in tokens
        ),
    )


def language(text):
    if re.search(r"[\u0600-\u06ff]", text):
        return "ar"
    fr = {"facture", "fournisseur", "client", "devise", "paiement", "montant", "reçu"}
    en = {"invoice", "supplier", "customer", "currency", "payment", "due", "receipt"}
    tokens = set(words(text))
    scores = [len(tokens & fr), len(tokens & en)]
    return (
        "und" if scores[0] == scores[1] else ("fr" if scores[0] > scores[1] else "en")
    )
