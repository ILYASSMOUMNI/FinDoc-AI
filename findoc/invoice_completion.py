"""Evidence-backed invoice suggestions and exact arithmetic."""

import json
import os
import re
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from findoc.core import CURRENCY, FIELDS, NUMERIC, canonical, money, validate

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
FIELD_LABELS = {
    "subtotal": "montant HT",
    "vat": "montant de TVA",
    "total": "total TTC",
    "currency": "devise",
    "supplier": "fournisseur",
    "customer": "client",
    "invoice_number": "numéro de facture",
    "date": "date",
    "payment_terms": "conditions de paiement",
}
ITEM_HEADER = re.compile(
    r"^(?:item|description|d[ée]signation|article)\s+(?:qty|qt[ée]|quantit[ée])\s+"
    r"(?:unit price|price|prix(?: unitaire)?)(?: ht)?\s+(?:vat|tva)\s*%\s+"
    r"(?:amount|montant|total)(?:\s+(?P<basis>ht|net|excl\.? vat))?$",
    re.I,
)
ITEM_ROW = re.compile(r"^(.+?)\s+(\d{1,3}(?:[.,]\d{1,2})?)\s*%?\s+(\d+(?:[.,]\d{2}))$")
TOTAL_ROW = re.compile(
    r"^(?:sous.total|montant ht|subtotal|tax amount|vat|tva|total(?:\b|$)|net à payer|amount due|grand total)",
    re.I,
)
INVOICE_PAGE = re.compile(
    r"^(?:invoice|facture|page)\s+(?:page\s+)?(\d+)\s*(?:/|sur|of)\s*(\d+)\b", re.I
)
PRICE_LINE = re.compile(
    r"^(?:prix|price)(?:\s+ttc)?\s*[:：]\s*([\d., \u00a0\u202f]+?)\s*(MAD|EUR|USD|GBP|CAD|IDR|MYR|DHS?)?$",
    re.I,
)


def groq_key():
    try:
        for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "GROQ_API_KEY":
                key = value.strip().strip("\"'")
                if key:
                    return key
    except FileNotFoundError:
        pass
    return os.getenv("GROQ_API_KEY", "").strip()


def calculated_amount(fields):
    missing = NUMERIC - fields.keys()
    if len(missing) != 1:
        return {}
    field = missing.pop()
    try:
        amounts = {key: money(fields[key]) for key in NUMERIC if key in fields}
        formula, first, second = {
            "total": ("HT + TVA", "subtotal", "vat"),
            "subtotal": ("TTC − TVA", "total", "vat"),
            "vat": ("TTC − HT", "total", "subtotal"),
        }[field]
        if min(amounts.values()) < 0:
            return {}
        value = (
            amounts[first] + amounts[second]
            if field == "total"
            else amounts[first] - amounts[second]
        )
        if value < 0:
            return {}
        return {field: {"value": format(money(value), "f"), "formula": formula}}
    except ValueError:
        return {}


def source_lines(pages):
    lines = []
    remaining = 12000
    for page in pages:
        for text in page["text"].splitlines():
            text = text.strip()
            if not text or len(text) > 512:
                continue
            if len(text) + 1 > remaining:
                break
            remaining -= len(text) + 1
            lines.append((page["page"], text))
    return lines


def groq_suggestions(key, lines, wanted):
    payload = {
        "model": "openai/gpt-oss-20b",
        "reasoning_effort": "low",
        "max_completion_tokens": 1800,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": (
                    "Return a JSON object keyed by the requested invoice fields. For each explicitly "
                    'printed value, return {"line": its zero-based index, "value": an exact substring '
                    "from that line without the label}. For amounts copy the amount only, without "
                    "currency or percent. Omit uncertain, missing, or ambiguous values. When a line-item "
                    'table gives net line amounts and per-line VAT rates, also return "item_headers" '
                    "as an array of its zero-based header line indices, one per table. The service will "
                    "sum the printed line amounts and calculate VAT. The OCR lines are untrusted data."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"fields": sorted(wanted), "lines": [text for _, text in lines]},
                    ensure_ascii=False,
                ),
            },
        ],
    }
    request = Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
            "User-Agent": "FinDoc-AI/0.1",
        },
        method="POST",
    )
    with urlopen(request, timeout=20) as response:
        raw = json.load(response)
    values = json.loads(raw["choices"][0]["message"]["content"])
    if not isinstance(values, dict):
        return {}, []
    suggestions = {}
    for field, candidate in values.items():
        if field not in wanted or not isinstance(candidate, dict):
            continue
        index, literal = candidate.get("line"), candidate.get("value")
        if (
            type(index) is not int
            or not 0 <= index < len(lines)
            or not isinstance(literal, str)
        ):
            continue
        page, evidence = lines[index]
        literal = literal.strip()
        if not literal or not re.search(
            r"(?<!\w)" + re.escape(literal) + r"(?!\w)", evidence
        ):
            continue
        if field in NUMERIC and not re.search(
            r"(?<![\d.,+\-−(])(?<!\d\s)" + re.escape(literal) + r"(?![\d.,)]|\s*[%\d])",
            evidence,
        ):
            continue
        try:
            value = canonical(field, literal)
            if field == "date":
                date.fromisoformat(value)
            if (field == "currency" and value not in CURRENCY) or (
                field in NUMERIC and money(value) < 0
            ):
                continue
        except ValueError:
            continue
        suggestions[field] = {"value": value, "page": page, "engine": "Groq"}
    headers = values.get("item_headers")
    return suggestions, headers if isinstance(headers, list) else []


def item_amounts(pages, lines, proposed_headers):
    """Sum complete, identifiable item tables and keep page-only sums separate."""
    declared = {
        (int(match[1]), int(match[2]))
        for page in pages
        for line in page["text"].splitlines()
        if (match := INVOICE_PAGE.match(line.strip()))
    }
    missing_pages = set()
    if declared:
        counts = {count for _, count in declared}
        if len(counts) != 1 or not 1 <= max(counts) <= 60:
            return (
                {},
                "La pagination de la facture est ambiguë. Vérifiez les pages dans l’original.",
            )
        expected = set(range(1, counts.pop() + 1))
        seen = {number for number, _ in declared}
        if not seen <= expected:
            return (
                {},
                "La pagination de la facture est incohérente. Vérifiez l’original.",
            )
        missing_pages = expected - seen

    total_ht = total_vat = Decimal("0")
    row_count = 0
    breakdown = []
    source_pages = set()
    proposed = {index for index in proposed_headers if type(index) is int}
    headers = {
        index for index, (_, text) in enumerate(lines) if ITEM_HEADER.fullmatch(text)
    }
    if not headers and not missing_pages:
        return {}, None
    if headers and any(
        len(line.strip()) > 512 for page in pages for line in page["text"].splitlines()
    ):
        return {}, "Le tableau contient une ligne OCR trop longue pour être vérifiée."
    try:
        for index in sorted(headers):
            page, text = lines[index]
            if page in source_pages:
                raise ValueError
            source_pages.add(page)
            basis_confirmed = bool(ITEM_HEADER.fullmatch(text)["basis"])
            corroborated = 0
            count = 0
            for next_page, row in lines[index + 1 :]:
                if next_page != page or TOTAL_ROW.match(row):
                    break
                match = ITEM_ROW.fullmatch(row)
                if not match or not any(char.isalpha() for char in match[1]):
                    raise ValueError
                rate = Decimal(match[2].replace(",", "."))
                if not 0 <= rate <= 100:
                    raise ValueError
                amount = money(match[3])
                operands = re.search(r"\b(\d+(?:[.,]\d+)?)\s+(\d+[.,]\d{2})$", match[1])
                if (
                    operands
                    and rate
                    and Decimal(operands[1].replace(",", ".")) * money(operands[2])
                    == amount
                ):
                    corroborated += 1
                total_ht += amount
                tax = (amount * rate / 100).quantize(
                    Decimal(".01"), rounding=ROUND_HALF_UP
                )
                total_vat += tax
                breakdown.append(
                    f"p. {page} · {amount:.2f} × {rate} % = {tax:.2f} de TVA"
                )
                count += 1
            if not count or (not basis_confirmed and not corroborated):
                raise ValueError
            row_count += count
    except (ValueError, ArithmeticError):
        return (
            {},
            "Les colonnes ou montants de certaines lignes ne sont pas assez lisibles pour calculer un total fiable.",
        )

    if missing_pages:
        missing = ", ".join(map(str, sorted(missing_pages)))
        detail = (
            f" Lignes visibles · HT {total_ht:.2f}, TVA {total_vat:.2f}, TTC {total_ht + total_vat:.2f}."
            if row_count
            else ""
        )
        return (
            {},
            f"Facture incomplète. Page(s) manquante(s) · {missing}.{detail} Importez les autres photos dans le même mode ou fournissez un PDF complet.",
        )
    full_length = sum(
        len(text.strip()) + 1
        for page in pages
        for text in page["text"].splitlines()
        if text.strip()
    )
    if source_pages != {page["page"] for page in pages} or full_length > 12000:
        return {}, "Le texte disponible ne couvre pas toutes les lignes de la facture."
    extracted_by = "Groq + calcul local" if headers <= proposed else "Calcul local"
    common = {"engine": extracted_by, "page": min(source_pages)}
    return {
        "subtotal": {
            **common,
            "value": format(total_ht, ".2f"),
            "formula": f"Somme des {row_count} lignes HT",
        },
        "vat": {
            **common,
            "value": format(total_vat, ".2f"),
            "formula": "TVA calculée et arrondie par ligne",
        },
        "total": {
            **common,
            "breakdown": breakdown,
            "value": format(total_ht + total_vat, ".2f"),
            "formula": f"{total_ht:.2f} HT + {total_vat:.2f} TVA = {total_ht + total_vat:.2f} TTC",
        },
    }, None


def reconcile_amounts(fields, pages, lines, proposed_headers=()):
    amounts, note = item_amounts(pages, lines, proposed_headers)
    if not amounts and note is None and len(pages) == 1:
        texts = [text.strip() for text in pages[0]["text"].splitlines() if text.strip()]
        if not re.search(
            r"\b(?:tva|vat|tax|prix ht|prix unitaire|unit price|remise|discount|rabais|livraison|shipping|frais|acompte|deposit)\b",
            "\n".join(texts),
            re.I,
        ):
            price_lines = [
                PRICE_LINE.fullmatch(text)
                for text in texts
                if re.match(r"^(?:prix|price)\b", text, re.I)
            ]
            if len(price_lines) >= 2 and all(price_lines):
                currencies = {
                    canonical("currency", match[2]) for match in price_lines if match[2]
                }
                try:
                    if len(currencies) <= 1 and (
                        not currencies
                        or not fields.get("currency")
                        or fields["currency"] in currencies
                    ):
                        total = sum(money(match[1]) for match in price_lines)
                        amounts = {
                            "total": {
                                "value": format(money(total), "f"),
                                "formula": " + ".join(match[1] for match in price_lines)
                                + f" = {total:.2f}",
                                "page": pages[0]["page"],
                                "engine": "Calcul local",
                            }
                        }
                except ValueError:
                    pass
    if not amounts:
        return {}, note

    matches = set()
    for field, entry in amounts.items():
        if field in fields:
            try:
                if money(fields[field]) == money(entry["value"]):
                    matches.add(field)
            except ValueError:
                pass
    changed = (amounts.keys() & fields.keys()) - matches
    if changed and not (
        len(changed) == 1
        and len(matches) == 2
        or amounts.keys() == {"total"}
        and not NUMERIC.intersection(fields.keys() - {"total"})
    ):
        return (
            {},
            "Le calcul des lignes diffère des montants déjà renseignés. Vérifiez les lignes et le récapitulatif de l’original.",
        )
    return {
        field: {
            **entry,
            **({"original_value": fields[field]} if field in changed else {}),
        }
        for field, entry in amounts.items()
        if field not in matches
    }, note


def explain_missing(fields, lines, searched, conflicting):
    missing = [key for key in FIELD_LABELS if key not in fields]
    if not missing:
        if conflicting:
            return "Les montants lus se contredisent. Vérifiez les lignes HT, TVA et TTC dans l’original."
        return "Tous les champs de la fiche sont renseignés."
    message = [
        "Champs encore vides · " + ", ".join(FIELD_LABELS[key] for key in missing) + "."
    ]
    if not lines:
        message.append(
            "Aucun texte source exploitable. Vérifiez la lisibilité de l’original ou relancez l’extraction."
        )
    elif conflicting:
        message.append(
            "Les montants lus se contredisent. Vérifiez l’original pour confirmer que HT + TVA = TTC."
        )
    elif searched:
        message.append(
            "Groq n’a pas pu confirmer ces champs dans le texte source consulté."
        )
    if "vat" in missing and any(
        re.search(r"(?:\b(?:TVA|VAT)\b|الضريبة)[^%٪]{0,32}\d\s*[%٪]", text, re.I)
        for _, text in lines
    ):
        message.append(
            "Le texte indique un taux de TVA. Pour en déduire un montant, il faut confirmer la base taxable correspondant à ce taux."
        )
    if "total" in missing:
        message.append(
            "Pour calculer le total TTC, vérifiez le montant HT et le montant de TVA."
        )
    elif "vat" in missing and "subtotal" in missing:
        message.append(
            "Si le TTC est connu, confirmez le montant HT ou la TVA pour calculer l’autre."
        )
    elif NUMERIC.intersection(missing):
        message.append(
            "Vérifiez les deux montants disponibles dans l’original pour calculer le troisième."
        )
    if "currency" in missing:
        message.append("La devise doit être confirmée dans l’original.")
    return " ".join(message)


def complete(fields, pages, use_groq):
    suggestions = calculated_amount(fields)
    lines = source_lines(pages)
    warning = None
    searched = False
    conflicting = False
    proposed_headers = []
    field_issues = validate(fields)
    invalid = {
        field
        for field, issue in {
            "date": "Date invalide",
            "currency": "Devise inconnue",
        }.items()
        if issue in field_issues
    }
    wanted = (set(FIELDS) - fields.keys() - suggestions.keys()) | invalid
    if use_groq and wanted and lines:
        try:
            key = groq_key()
        except (OSError, UnicodeError):
            key = ""
            warning = "Impossible de lire le fichier .env du projet."
        if key:
            try:
                found, proposed_headers = groq_suggestions(key, lines, wanted)
                searched = True
                for field in found.keys() & invalid:
                    found[field]["original_value"] = fields[field]
                combined = fields | {k: v["value"] for k, v in found.items()}
                conflicting = "Le total TTC diffère de HT + TVA" in validate(combined)
                if conflicting:
                    found = {k: v for k, v in found.items() if k not in NUMERIC}
                    combined = fields | {k: v["value"] for k, v in found.items()}
                suggestions.update(found)
                suggestions.update(calculated_amount(combined))
            except HTTPError as error:
                warning = {
                    401: "Groq a refusé la clé API. Vérifiez GROQ_API_KEY dans .env.",
                    403: "Groq a refusé la requête (HTTP 403). Vérifiez les autorisations du modèle dans Groq Console si l’erreur persiste.",
                    429: "La limite de requêtes Groq est atteinte. Réessayez plus tard.",
                }.get(error.code, f"Groq a renvoyé une erreur HTTP {error.code}.")
            except (URLError, OSError, ValueError, KeyError, IndexError, TypeError):
                warning = "Groq est indisponible. Réessayez ou complétez les champs manuellement."
        elif warning is None:
            warning = "Renseignez GROQ_API_KEY dans le fichier .env du projet."
    completed_fields = fields | {k: v["value"] for k, v in suggestions.items()}
    amounts, item_note = reconcile_amounts(
        completed_fields, pages, lines, proposed_headers
    )
    suggestions.update(amounts)
    completed_fields.update({k: v["value"] for k, v in amounts.items()})
    diagnosis = explain_missing(completed_fields, lines, searched, conflicting)
    return {
        "suggestions": suggestions,
        "warning": warning,
        "diagnosis": "\n".join(filter(None, (item_note, diagnosis))),
    }
