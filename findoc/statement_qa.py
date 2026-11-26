"""Answer statement questions from extracted table cells and page references."""

import json
import re
from decimal import Decimal

from findoc.statements import folded
from findoc.store import db

METRICS = {
    "revenue": (
        "chiffre d'affaires",
        "chiffre d’affaires",
        "revenue",
        "net sales",
        "sales",
    ),
    "income": (
        "resultat net",
        "resultat de l'exercice",
        "net income",
        "net profit",
        "net earnings",
    ),
    "assets": ("total actif", "total de l'actif", "total assets", "total des actifs"),
    "liabilities": (
        "total passif",
        "total du passif",
        "total liabilities and equity",
        "total liabilities and shareholders' equity",
        "total des passifs",
    ),
    "cash": (
        "tresorerie a la cloture",
        "closing cash",
        "cash at end of period",
        "ending cash",
        "cash at the end",
    ),
    "operating": (
        "flux net d'exploitation",
        "flux net d’exploitation",
        "operating cash flow",
        "net cash from operating activities",
    ),
}
SUMMARY = re.compile(
    r"\b(resume(?:r)?|synthese|points cles|chiffres cles|summary|summari[sz]e|overview|key figures)\b"
)
COMPARE = re.compile(
    r"\b(compar\w*|evolution|variation|ecart|difference|progress\w*|a evolue|growth|chang\w*|increase|decrease|versus|vs)\b"
)
BALANCED = re.compile(
    r"(?:bilan|balance sheet).*(?:equilibr|balanc)|(?:actif|assets).*(?:egal|equal).*(?:passif|liabilities)"
)
MARGIN = re.compile(
    r"\b(marge nette|marge beneficiaire nette|net (?:profit )?margin)\b"
)
STATEMENT = re.compile(
    r"\b(bilan|compte de resultat|compte de produits et charges|etats? financiers?|balance sheet|income statement|cash flow statement|financial statements?)\b"
)
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


def _text(value):
    return re.sub(r"[^\w]+", " ", folded(value)).strip()


ALIASES = {
    name: tuple(_text(value) for value in aliases) for name, aliases in METRICS.items()
}
METRIC_TABLE = {
    "revenue": "income_statement",
    "income": "income_statement",
    "assets": "balance_sheet",
    "liabilities": "balance_sheet",
    "cash": "cash_flow",
    "operating": "cash_flow",
}


def documents(doc_id=None):
    where = " AND id=?" if doc_id is not None else ""
    with db() as conn:
        return [
            dict(row)
            for row in conn.execute(
                "WITH statements AS (SELECT id,name,status,result,digest, row_number() OVER ("
                "PARTITION BY digest ORDER BY (status='verified') DESC, id DESC) AS choice "
                "FROM documents WHERE status IN ('review','verified') AND json_extract(result,'$.kind')='financial_statement'"
                + where
                + ") SELECT id,name,status,result FROM statements WHERE choice=1 ORDER BY id DESC",
                [doc_id] if doc_id is not None else [],
            )
        ]


def options():
    with db() as conn:
        return [
            dict(row)
            for row in conn.execute(
                "SELECT id,name,status,mode,json_extract(result,'$.kind') AS kind FROM documents "
                "WHERE status IN ('review','verified') AND result IS NOT NULL ORDER BY id DESC"
            )
        ]


def _contains(text, part):
    return f" {part} " in f" {text} "


def _metrics(text):
    return [
        name
        for name, aliases in ALIASES.items()
        if any(_contains(text, value) for value in aliases)
    ]


def _items(doc, metric, query):
    items = {}
    for table in json.loads(doc["result"])["tables"]:
        if metric is not None and table["kind"] != METRIC_TABLE[metric]:
            continue
        for row in table["rows"]:
            label = _text(row["label"])
            if metric is not None:
                matched = label in ALIASES[metric]
                if metric == "income":
                    matched |= (
                        label == "resultat net de l exercice"
                        and table["kind"] == "income_statement"
                    )
            else:
                matched = bool(label and len(label) >= 4 and _contains(query, label))
            if not matched:
                continue
            for period, cell in zip(table["periods"], row["cells"]):
                if cell["amount"] is None:
                    continue
                amount = Decimal(cell["amount"]) * table["scale"]
                ident = (row["label"], period, table["currency"], amount, table["page"])
                items[ident] = dict(
                    label=row["label"],
                    period=period,
                    currency=table["currency"],
                    value=amount,
                    page=table["page"],
                )
    return list(items.values())


def _number(value):
    display = (
        format(value, ",.2f")
        if value == value.quantize(Decimal(".01"))
        else format(value, ",f")
    )
    return display.replace(",", " ").replace(".", ",")


def _amount(item):
    return _number(item["value"]) + (
        " " + item["currency"] if item["currency"] else " (devise absente)"
    )


def _header(doc):
    if doc["status"] == "verified":
        return doc["name"] + " · valeurs vérifiées"
    return doc["name"] + " · extraction à vérifier"


def _answer(doc, lines, items):
    pages = sorted({item["page"] for item in items})
    return {
        "answer": "\n".join([_header(doc), *lines]),
        "citations": [
            {"id": doc["id"], "name": doc["name"], "page": page} for page in pages
        ],
    }


def _period_items(items, years):
    if not years:
        return items
    return [
        item for year in years for item in items if year in YEAR.findall(item["period"])
    ]


def ask_statements(question, history, filters):
    """Use reviewed values when available, label provisional extraction explicitly."""
    if set(filters) - {"id"}:
        return None
    query = _text(question)
    metrics = _metrics(query)
    years = list(dict.fromkeys(YEAR.findall(question)))
    if not metrics and query.startswith(("et ", "and ", "en ", "in ")) and years:
        prev = next(
            (
                item.get("content", "")
                for item in reversed(history)
                if isinstance(item, dict)
                and item.get("role") == "user"
                and isinstance(item.get("content"), str)
            ),
            "",
        )
        metrics = _metrics(_text(prev))
    summary = bool(SUMMARY.search(query))
    balanced = bool(BALANCED.search(query))
    margin = bool(MARGIN.search(query))
    comparison = bool(COMPARE.search(query))
    requested = metrics or summary or balanced or margin or STATEMENT.search(query)
    if not requested and "id" not in filters:
        return None
    candidates = documents(filters.get("id"))
    if not candidates:
        return (
            {
                "answer": "Importez un état financier pour poser cette question.",
                "citations": [],
            }
            if requested and "id" not in filters
            else None
        )
    named = [doc for doc in candidates if _contains(query, _text(doc["name"]))]
    if named:
        candidates = named
    if len(candidates) > 1:
        return {
            "answer": "Choisissez l’état financier à analyser dans la liste au-dessus de la question.",
            "citations": [],
        }
    doc = candidates[0]
    if margin:
        revenue = _period_items(_items(doc, "revenue", query), years)
        income = _period_items(_items(doc, "income", query), years)
        lines, used = [], []
        for period in dict.fromkeys(item["period"] for item in revenue):
            sales_vals = [item for item in revenue if item["period"] == period]
            net_vals = [item for item in income if item["period"] == period]
            if len(sales_vals) != 1 or len(net_vals) != 1:
                continue
            sales, net = sales_vals[0], net_vals[0]
            if (
                sales["value"] <= 0
                or not sales["currency"]
                or sales["currency"] != net["currency"]
            ):
                continue
            ratio = (net["value"] / sales["value"] * 100).quantize(Decimal(".01"))
            lines.append(
                f"{period} · marge nette de {_number(ratio)} % ({_amount(net)} de résultat net ÷ {_amount(sales)} de chiffre d’affaires)."
            )
            used.extend([net, sales])
        if not lines:
            lines.append(
                "Il faut un chiffre d’affaires positif et un résultat net de la même période et devise."
            )
        return _answer(doc, lines, used)
    if balanced:
        sides = [
            _period_items(_items(doc, metric, query), years)
            for metric in ("assets", "liabilities")
        ]
        pairs = []
        for period in dict.fromkeys(item["period"] for item in sides[0]):
            assets, liabilities = (
                [item for item in group if item["period"] == period] for group in sides
            )
            if len(assets) == len(liabilities) == 1:
                asset, liability = assets[0], liabilities[0]
                if asset["currency"] and asset["currency"] == liability["currency"]:
                    pairs.append((asset, liability))
        if pairs:
            lines = []
            for asset, liability in pairs:
                check = (
                    "Les deux montants sont égaux."
                    if asset["value"] == liability["value"]
                    else "Les deux montants diffèrent."
                )
                lines.append(
                    f"{asset['period']} · Actif {_amount(asset)} · Passif et capitaux propres {_amount(liability)}. {check}"
                )
            return _answer(doc, lines, [item for pair in pairs for item in pair])
        return _answer(
            doc,
            [
                "Aucun couple actif/passif comparable dans les périodes et devises demandées."
            ],
            [],
        )
    if summary:
        groups = [
            _period_items(_items(doc, metric, query), years)
            for metric in ("revenue", "income", "assets", "cash")
        ]
    elif metrics:
        groups = [
            _period_items(_items(doc, metric, query), years) for metric in metrics
        ]
    else:
        groups = [_period_items(_items(doc, None, query), years)]
    lines, used = [], []
    for items in groups:
        if not items:
            continue
        if not years:
            items = sorted(
                items,
                key=lambda item: (YEAR.findall(item["period"]) or [""], item["period"]),
                reverse=True,
            )
        if comparison:
            if len({item["period"] for item in items}) < 2:
                lines.append(
                    f"{items[0]['label']} · deux périodes sont nécessaires pour calculer un écart."
                )
            elif len(items) > 2 and not years:
                lines.append(
                    f"{items[0]['label']} · indiquez les deux années à comparer."
                )
            elif (
                len(items) != 2
                or items[0]["currency"] is None
                or items[0]["currency"] != items[1]["currency"]
            ):
                lines.append(
                    f"{items[0]['label']} · la comparaison exige une seule valeur par période dans la même devise."
                )
            else:
                recent, former = sorted(
                    items,
                    key=lambda item: YEAR.findall(item["period"]) or [item["period"]],
                    reverse=True,
                )
                delta = recent["value"] - former["value"]
                direction = (
                    "Hausse" if delta > 0 else "Baisse" if delta < 0 else "Variation"
                )
                detail = f"{direction} de {_number(abs(delta))} {recent['currency']}"
                if former["value"] > 0:
                    percent = (abs(delta) / former["value"] * 100).quantize(
                        Decimal(".01")
                    )
                    detail += f" ({_number(percent)} %)"
                lines.append(
                    f"{detail} entre {former['period']} et {recent['period']}."
                )
        used.extend(items[:8])
        lines.extend(
            f"{item['label']} · {item['period']} · {_amount(item)}"
            for item in items[:8]
        )
    if not lines:
        if "id" in filters and not requested:
            return None
        lines.append(
            "Aucune valeur correspondant à ce poste et à cette période dans les tableaux."
        )
    return _answer(doc, lines, used)
