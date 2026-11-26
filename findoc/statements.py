"""Extract and review period-aligned financial statement rows."""

import csv
import io
import math
import re
import unicodedata
from decimal import Decimal
from statistics import median

TITLES = {
    "balance_sheet": r"bilan(?: comptable| consolide| financier)?|balance sheets?|statements? of financial position|الميزانية العمومية|قايمة المركز المالي",
    "income_statement": r"compte de resultat(?: consolide)?|compte (?:de |des )?produits et charges|cpc|income statements?|profit and loss(?: statements?)?|statements? of (?:operations|income)|قايمة الدخل",
    "cash_flow": r"(?:tableau|etat) des flux de tresorerie|cash flow statements?|statements? of cash flows|قايمة التدفقات النقدية",
}
KINDS = {
    "balance_sheet": "Bilan",
    "income_statement": "Compte de résultat",
    "cash_flow": "Flux de trésorerie",
}
SECTIONS = re.compile(
    r"^(?:actif|passif|capitaux propres|actifs?(?: courants?| non courants?| immobilises?)?"
    r"|passifs?(?: courants?| non courants?)?|assets|current assets|non.current assets"
    r"|liabilities(?: and equity)?|equity|produits|charges|resultat|revenue|expenses"
    r"|(?:operating|investing|financing) activities|(?:activites|flux) (?:d['’](?:exploitation|investissement)|de financement))$"
)
PERIOD = re.compile(
    r"(?:\d{1,2}[/.\-]\d{1,2}[/.\-])?(?:19|20)\d{2}|n(?:\s?[-−]\s?\d)?", re.I
)
CURRENCY = re.compile(
    r"\b(?:[km]\s*)?(MAD|DHS?|EUR|USD|GBP|CAD|CHF|XOF|XAF)\b|€|\$", re.I
)
AMOUNT = re.compile(r"(?:\d{1,3}(?:[ ',.]\d{3})+|\d+)(?:[,.]\d{1,4})?")
DASHES = {"-", "–", "—", "−"}


def folded(text):
    return "".join(
        c
        for c in unicodedata.normalize("NFKD", text.casefold())
        if not unicodedata.combining(c)
    ).strip()


def title_kind(text):
    for line in text.splitlines():
        line = folded(line)
        for kind, pattern in TITLES.items():
            if re.fullmatch(
                rf"(?:{pattern})(?:\s*[-–—:]\s*.*|\s+(?:au|as at|for the year|exercice)\b.*|\s*\(suite\))?",
                line,
            ):
                return kind
    return None


def inferred_kind(text):
    text = folded(text)
    if re.search(
        r"(?m)^\s*(?:total (?:de l['’])?actif|total assets)\b", text
    ) and re.search(
        r"(?m)^\s*(?:total (?:du )?passif|total liabilities and equity)\b", text
    ):
        return "balance_sheet"
    if re.search(
        r"(?m)^\s*(?:chiffre d['’]affaires|total revenue|net sales)\b", text
    ) and re.search(r"(?m)^\s*(?:resultat net|net income|net profit)\b", text):
        return "income_statement"
    return None


def statement_document(text):
    return bool(
        title_kind(text)
        or re.search(
            r"\betats financiers\b|\bfinancial statements\b|القوايم المالية",
            folded(text),
        )
        or inferred_kind(text)
    )


def parse_amount(raw):
    if raw is None or not raw.strip() or raw.strip() in DASHES:
        return None
    value = (
        unicodedata.normalize("NFKC", raw).strip().replace("−", "-").replace("’", "'")
    )
    negative = value.startswith("(") and value.endswith(")")
    if negative:
        value = value[1:-1].strip()
    elif value.startswith(("+", "-")):
        negative = value[0] == "-"
        value = value[1:].strip()
    if not AMOUNT.fullmatch(value):
        raise ValueError(f"Montant illisible · {raw}")
    value = value.replace(" ", "").replace("'", "")
    sep = max(value.rfind(","), value.rfind("."))
    if sep < 0:
        number = Decimal(value)
    elif re.fullmatch(r"\d{1,3}([,.])\d{3}(?:\1\d{3})*", value):
        number = Decimal(value.replace(",", "").replace(".", ""))
    else:
        number = Decimal(
            value[:sep].replace(",", "").replace(".", "") + "." + value[sep + 1 :]
        )
    return format(-number if negative else number, "f")


def pdf_words(textpage, bounds):
    """Keep PDF text geometry in top-left 0–1000 coordinates, omitting rotated watermarks."""
    from pypdfium2.raw import FPDFText_GetCharAngle, FPDFText_GetUnicode

    left, bottom, right, top = bounds
    words, boxes = [], []
    word, rectangle = "", None
    for i in range(textpage.count_chars()):
        ch = chr(FPDFText_GetUnicode(textpage.raw, i) or 32)
        if (
            not ch.isspace()
            and abs(math.sin(FPDFText_GetCharAngle(textpage.raw, i))) < 0.2
        ):
            x1, y1, x2, y2 = textpage.get_charbox(i)
            box = [
                (x1 - left) * 1000 / (right - left),
                (top - y2) * 1000 / (top - bottom),
                (x2 - left) * 1000 / (right - left),
                (top - y1) * 1000 / (top - bottom),
            ]
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            if rectangle and (
                abs(box[1] - rectangle[1]) > 9
                or box[0] - rectangle[2] > 10
                or box[0] < rectangle[0] - 4
            ):
                words.append(word)
                boxes.append(rectangle)
                word, rectangle = "", None
            if rectangle:
                rectangle = [
                    min(rectangle[0], box[0]),
                    min(rectangle[1], box[1]),
                    max(rectangle[2], box[2]),
                    max(rectangle[3], box[3]),
                ]
            else:
                rectangle = box
            word += ch
        elif word:
            words.append(word)
            boxes.append(rectangle)
            word, rectangle = "", None
    if word:
        words.append(word)
        boxes.append(rectangle)
    return words, boxes


def visual_rows(words, boxes):
    tokens = [
        (word, box)
        for word, box in zip(words, boxes)
        if word and box[2] > box[0] and box[3] > box[1]
    ]
    if not tokens:
        return []
    height = median(box[3] - box[1] for _, box in tokens)
    lines = []
    for word, box in sorted(
        tokens, key=lambda pair: (pair[1][1] + pair[1][3], pair[1][0])
    ):
        center = (box[1] + box[3]) / 2
        if not lines or abs(center - lines[-1][0]) > height * 0.55:
            lines.append((center, []))
        lines[-1][1].append((word, box))
    rows = []
    for _, line in lines:
        cells = []
        for word, box in sorted(line, key=lambda pair: pair[1][0]):
            if cells and box[0] - cells[-1][1][2] <= max(11, height * 1.35):
                text, previous = cells.pop()
                cells.append(
                    (
                        text + " " + word,
                        [
                            previous[0],
                            min(previous[1], box[1]),
                            max(previous[2], box[2]),
                            max(previous[3], box[3]),
                        ],
                    )
                )
            else:
                cells.append((word, box))
        rows.append(cells)
    return rows


def _currency(text):
    match = CURRENCY.search(text)
    if match:
        code = (match[1] or match[0]).upper()
        return {"DH": "MAD", "DHS": "MAD", "€": "EUR", "$": "$"}.get(code, code)
    return None


def _scale(text):
    text = folded(text)
    if re.search(r"\b(?:millions?|mdh|m\s?(?:mad|eur|usd))\b", text):
        return 1_000_000
    if re.search(r"\b(?:milliers?|thousands?|kdh|k\s?(?:mad|eur|usd))\b", text):
        return 1000
    return None


def _amounts(cells):
    values = []
    for raw, box in cells[1:]:
        raw = raw.strip()
        try:
            value = parse_amount(raw)
        except ValueError:
            continue
        values.append((raw, value, box))
    return values


def balance_lanes(rows):
    """Separate adjacent asset and liability panels when both headers are explicit."""
    for index, cells in enumerate(rows):
        if folded(cells[0][0]) not in {"actif", "assets"}:
            continue
        right = next(
            (
                box
                for raw, box in cells[1:]
                if folded(raw) in {"passif", "liabilities and equity", "liabilities"}
            ),
            None,
        )
        if right is None or right[0] - cells[0][1][0] < 210:
            continue
        cut = right[0] - 15
        left_panel, right_panel = [], []
        subsets = ((left_panel, lambda x: x < cut), (right_panel, lambda x: x >= cut))
        for line in rows[index:]:
            for panel, belongs in subsets:
                chunk = [cell for cell in line if belongs(cell[1][0])]
                if chunk:
                    panel.append(chunk)
        return rows[:index] + left_panel + [[("Bilan", right)]] + right_panel
    return rows


class StatementReader:
    """Carry explicit statement headers and periods onto continuation pages."""

    def __init__(self):
        self.detected = False
        self.kind = None
        self.section = ""
        self.period = None
        self.columns = []
        self.currency = None
        self.scale = 1

    def read(self, page, number):
        rows = visual_rows(page["words"], page["boxes"])
        text = "\n".join(" ".join(cell for cell, _ in line) for line in rows)
        detected = statement_document(text) or statement_document(page["text"])
        if not detected and not self.detected:
            return []
        if not detected and re.search(
            r"(?im)^\s*(?:facture|invoice)\s*(?:no|n[°º]|#|:)\b", text
        ):
            return []
        if not self.detected:
            year = re.search(
                r"\b(?:exercice|year|au|ended)\s+(?:\d{1,2}/\d{1,2}/)?((?:19|20)\d{2})\b",
                folded(text),
            )
            self.period = year[1] if year else None
        self.detected = True
        kinds = {
            kind
            for line in rows
            if (kind := title_kind(" ".join(raw for raw, _ in line)))
        }
        if not kinds and not self.kind:
            self.kind = inferred_kind(page["text"]) or inferred_kind(text)
        if kinds == {"balance_sheet"} or (not kinds and self.kind == "balance_sheet"):
            rows = balance_lanes(rows)
        groups = []
        candidates = []
        note_x = None

        def finish():
            if not candidates:
                return
            anchors = self.columns
            inferred = not anchors
            if inferred:
                longest = max(candidates, key=lambda row: len(row["amounts"]))[
                    "amounts"
                ]
                anchors = [
                    (self.period if len(longest) == 1 else None, box[2])
                    for _, _, box in longest
                ]
            pending = []
            for row in candidates:
                amounts = row.pop("amounts")
                cells = [dict(amount=None, raw=None) for _ in anchors]
                ambiguous = False
                for raw, amount, box in amounts:
                    nearest = min(
                        range(len(anchors)), key=lambda i: abs(anchors[i][1] - box[2])
                    )
                    if len(anchors) > 1:
                        separation = min(
                            abs(anchors[nearest][1] - x)
                            for i, (_, x) in enumerate(anchors)
                            if i != nearest
                        )
                        if (
                            abs(anchors[nearest][1] - box[2])
                            > max(24, separation * 0.48)
                            or cells[nearest]["raw"] is not None
                        ):
                            ambiguous = True
                            continue
                    cells[nearest] = {"amount": amount, "raw": raw}
                row["cells"] = cells
                if ambiguous:
                    pending.append(f"Ligne à contrôler · {row['label']}")
            if any(not label for label, _ in anchors):
                pending.append("Périodes à renseigner dans les en-têtes.")
            groups.append(
                dict(
                    kind=self.kind or "statement",
                    page=number,
                    currency=self.currency,
                    scale=self.scale,
                    periods=[
                        label or f"Colonne {i + 1}"
                        for i, (label, _) in enumerate(anchors)
                    ],
                    rows=candidates.copy(),
                    issues=pending,
                    engine=page["engine"],
                )
            )
            candidates.clear()

        for cells in rows:
            label, label_box = cells[0]
            joined = " ".join(part for part, _ in cells)
            kind = title_kind(joined)
            if kind:
                finish()
                self.kind, self.section, self.columns = kind, "", []
                note_x = None
                self.currency = _currency(joined) or self.currency
                self.scale = _scale(joined) or self.scale
                continue
            tail = cells[1:]
            header_cells = [
                (re.sub(r"\s+", "", raw), box[2])
                for raw, box in tail
                if PERIOD.fullmatch(raw)
            ]
            other_header_cells = [
                raw
                for raw, _ in tail
                if not PERIOD.fullmatch(raw)
                and folded(raw) not in {"note", "notes", "ref."}
                and not _currency(raw)
            ]
            if (
                header_cells
                and not other_header_cells
                and (
                    len(header_cells) > 1
                    or folded(label)
                    in {
                        "poste",
                        "libelle",
                        "rubrique",
                        "description",
                        "actif",
                        "passif",
                        "produits",
                        "charges",
                        "period",
                        "periode",
                        "exercice",
                    }
                )
            ):
                finish()
                self.columns = header_cells
                note_x = next(
                    (
                        box[2]
                        for raw, box in tail
                        if folded(raw) in {"note", "notes", "ref."}
                    ),
                    None,
                )
                self.currency = _currency(joined) or self.currency
                self.scale = _scale(joined) or self.scale
                if SECTIONS.fullmatch(folded(label)):
                    self.section = label
                continue
            amounts = [
                (raw, value, box)
                for raw, value, box in _amounts(cells)
                if note_x is None or abs(note_x - box[2]) > 22
            ]
            if SECTIONS.fullmatch(folded(label)) and not amounts:
                self.section = label
                self.currency = _currency(joined) or self.currency
                self.scale = _scale(joined) or self.scale
            elif (
                self.kind
                and amounts
                and re.search(r"[^\W\d_]", label)
                and not re.match(r"(?i)^page\b", label)
            ):
                candidates.append(
                    dict(
                        section=self.section,
                        label=label,
                        amounts=amounts,
                        source_box=[
                            max(0, min(1000, round(v)))
                            for v in (
                                label_box[0],
                                label_box[1],
                                cells[-1][1][2],
                                cells[-1][1][3],
                            )
                        ],
                    )
                )
            elif not amounts:
                unit, unit_scale = _currency(joined), _scale(joined)
                if unit or unit_scale:
                    self.currency = unit or self.currency
                    self.scale = unit_scale or self.scale
                if len(cells) == 1 and PERIOD.fullmatch(label):
                    self.period = label
        finish()
        return groups


def statement_issues(tables):
    totals = {}
    for table in tables:
        if table["kind"] != "balance_sheet":
            continue
        for row in table["rows"]:
            label = folded(row["label"])
            if label in {
                "total actif",
                "total assets",
                "total passif",
                "total liabilities and equity",
                "total liabilities and shareholders' equity",
            }:
                side = (
                    "asset"
                    if label in {"total actif", "total assets"}
                    else "liabilities"
                )
                for period, cell in zip(table["periods"], row["cells"]):
                    if cell["amount"] is not None:
                        totals.setdefault(
                            (period, table["currency"], table["scale"]), {}
                        ).setdefault(side, set()).add(Decimal(cell["amount"]))
    return [
        f"Bilan {period} · total actif différent du total passif"
        for (period, _, _), sides in totals.items()
        if len(sides) == 2
        and all(len(v) == 1 for v in sides.values())
        and sides["asset"] != sides["liabilities"]
    ]


def review_tables(original, changes):
    if not isinstance(changes, list) or len(changes) != len(original) or not original:
        raise ValueError("Le nombre de tableaux à vérifier a changé.")
    reviewed = []
    for before, change in zip(original, changes):
        periods, row_changes = change.get("periods"), change.get("rows")
        if (
            not isinstance(periods, list)
            or len(periods) != len(before["periods"])
            or any(
                not isinstance(v, str)
                or not v.strip()
                or len(v) > 80
                or re.fullmatch(r"colonne \d+", folded(v))
                for v in periods
            )
            or len(set(v.strip().casefold() for v in periods)) != len(periods)
            or not isinstance(row_changes, list)
            or not row_changes
            or len(row_changes) > 800
        ):
            raise ValueError("Vérifiez les périodes et lignes du tableau.")
        currency = change.get("currency")
        scale = change.get("scale")
        if (
            not isinstance(currency, str)
            or not re.fullmatch(r"(?:[A-Za-z]{3}|\$)?", currency.strip())
            or type(scale) is not int
            or scale not in {1, 1000, 1_000_000}
        ):
            raise ValueError("Devise ou unité de présentation invalide.")
        rows, used = [], set()
        for row in row_changes:
            label, section, amounts = (
                row.get("label"),
                row.get("section"),
                row.get("amounts"),
            )
            origin = row.get("origin")
            if (
                not isinstance(label, str)
                or not label.strip()
                or len(label) > 250
                or not isinstance(section, str)
                or len(section) > 150
                or not isinstance(amounts, list)
                or len(amounts) != len(periods)
                or any(not isinstance(v, str) or len(v) > 50 for v in amounts)
            ):
                raise ValueError("Libellé ou cellules du tableau invalides.")
            if origin is None:
                previous = {}
            elif (
                type(origin) is int
                and 0 <= origin < len(before["rows"])
                and origin not in used
            ):
                used.add(origin)
                previous = before["rows"][origin]
            else:
                raise ValueError("Source de ligne invalide.")
            cells = [
                dict(amount=parse_amount(raw), raw=old.get("raw"))
                for raw, old in zip(amounts, previous.get("cells", [{}] * len(periods)))
            ]
            rows.append(
                dict(
                    label=label.strip(),
                    section=section.strip(),
                    cells=cells,
                    source_box=previous.get("source_box"),
                )
            )
        if not any(cell["amount"] is not None for row in rows for cell in row["cells"]):
            raise ValueError("Saisissez au moins un montant par tableau.")
        reviewed.append(
            dict(
                before,
                periods=[p.strip() for p in periods],
                currency=currency.strip().upper() or None,
                scale=scale,
                rows=rows,
                issues=[],
            )
        )
    return reviewed


def export_csv(tables):
    output = io.StringIO(newline="")
    writer = csv.writer(output, delimiter=";")
    writer.writerow(
        [
            "etat",
            "page",
            "section",
            "poste",
            "periode",
            "montant",
            "devise",
            "multiplicateur",
        ]
    )

    def safe(value):
        return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value

    for table in tables:
        for row in table["rows"]:
            for period, cell in zip(table["periods"], row["cells"]):
                writer.writerow(
                    [
                        KINDS.get(table["kind"], "État financier"),
                        table["page"],
                        safe(row["section"]),
                        safe(row["label"]),
                        safe(period),
                        cell["amount"],
                        table["currency"],
                        table["scale"],
                    ]
                )
    return output.getvalue().encode("utf-8-sig")
