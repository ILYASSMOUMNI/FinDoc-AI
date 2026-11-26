"""Compare predictions on identical annotated pages and regimes."""

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from findoc.core import NUMERIC, canonical
from research.data import dump, digest


def load_lines(path):
    with Path(path).open(encoding="utf8") as f:
        return [json.loads(s) for s in f if s.strip()]


def equal(k, a, b):
    try:
        return canonical(k, a).casefold().strip() == canonical(k, b).casefold().strip()
    except ValueError:
        return False


def key(row):
    return row["doc_id"], row["page"]


def entity_scores(pages):
    """Strict field type and boundary matching on *annotated* OCR words."""

    def spans(tags):
        output = set()
        field = None
        start = 0
        for i, tag in enumerate([*tags, "O"]):
            prefix, _, name = tag.partition("-")
            if field is not None and (prefix != "I" or name != field):
                output.add((field, start, i))
                field = None
            if name and field is None:
                field, start = name, i
        return output

    by_field = defaultdict(Counter)
    for expected, observed, mask in pages:
        truth = spans(expected)
        predicted = {s for s in spans(observed) if s[0] in mask}
        for label, group in (
            ("tp", truth & predicted),
            ("fp", predicted - truth),
            ("fn", truth - predicted),
        ):
            for field, _, _ in group:
                by_field[field][label] += 1

    def metrics(c):
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        return dict(
            precision=tp / max(1, tp + fp),
            recall=tp / max(1, tp + fn),
            f1=2 * tp / max(1, 2 * tp + fp + fn),
        )

    per_field = {field: metrics(c) for field, c in by_field.items()}
    return dict(
        micro=metrics(sum(by_field.values(), Counter())),
        per_field=per_field,
        macro_f1=statistics.mean(c["f1"] for c in per_field.values())
        if per_field
        else None,
    )


def score(ref, pred):
    cnt = Counter()
    counts = defaultdict(Counter)
    docs = defaultdict(list)
    delay = []
    errors = []
    for r in ref:
        p = pred[key(r)]
        if "kie" not in r.get("tasks", ["kie"]):
            continue
        truth = r["fields"]
        out = p["fields"]
        mask = set(r.get("supervised_fields", set(truth) | set(out)))
        correct = True
        for field in mask:
            a, b = truth.get(field), out.get(field)
            if a in ("", None) and b in ("", None):
                continue
            ok = a not in ("", None) and b not in ("", None) and equal(field, a, b)
            c = counts[field]
            c["tp"] += int(ok)
            c["fp"] += int(b not in ("", None) and not ok)
            c["fn"] += int(a not in ("", None) and not ok)
            cnt["expected"] += int(a not in ("", None))
            cnt["predicted"] += int(b not in ("", None))
            cnt["missing"] += int(a not in ("", None) and b in ("", None))
            cnt["hallucinated"] += int(a in ("", None) and b not in ("", None))
            if a not in ("", None) and field in NUMERIC:
                cnt["numeric"] += 1
                cnt["numeric_correct"] += int(ok)
            if not ok:
                correct = False
                if len(errors) < 500:
                    errors.append(
                        dict(
                            doc_id=r["doc_id"],
                            page=r["page"],
                            field=field,
                            expected=a,
                            predicted=b,
                        )
                    )
        docs[r["doc_id"]].append(correct)
        if p.get("engine") == "donut" and "valid_json" in p:
            cnt["structured"] += 1
            cnt["valid"] += int(p["valid_json"])
        delay.append(p["latency_ms"])

    def ratio(n, d):
        return n / d if d else None

    def pr(c):
        tp, fp, fn = (c[k] for k in ("tp", "fp", "fn"))
        return {
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "support": tp + fn,
        }

    total = sum(counts.values(), Counter())
    by_field = {k: pr(c) for k, c in counts.items()}
    macro = [v["f1"] for v in by_field.values() if v["f1"] is not None]
    metrics = dict(
        pages=len(delay),
        documents=len(docs),
        **pr(total),
        macro_f1=statistics.mean(macro) if macro else None,
        field_exact_match=ratio(total["tp"], cnt["expected"]),
        numeric_accuracy=ratio(cnt["numeric_correct"], cnt["numeric"]),
        document_accuracy=ratio(sum(all(v) for v in docs.values()), len(docs)),
        json_validity=ratio(cnt["valid"], cnt["structured"]),
        missing_rate=ratio(cnt["missing"], cnt["expected"]),
        hallucinated_rate=ratio(cnt["hallucinated"], cnt["predicted"]),
        per_field=by_field,
        p50_ms=float(np.percentile(delay, 50)) if delay else None,
        p95_ms=float(np.percentile(delay, 95)) if delay else None,
    )
    for name in ("peak_ram_mb", "peak_vram_mb"):
        vals = [p[name] for r in ref if (p := pred[key(r)]).get(name) is not None]
        metrics[name] = max(vals, default=None)
    for name, ed, den in [
        ("cer", "char_edits", "chars"),
        ("wer", "word_edits", "word_count"),
    ]:
        applicable = [pred[key(r)] for r in ref if ed in pred[key(r)]]
        metrics[name] = ratio(
            sum(x[ed] for x in applicable), sum(x[den] for x in applicable)
        )
    return metrics, errors


def compare(manifest, files, split, out):
    from matplotlib import pyplot as plt

    expected_hash = digest(manifest)
    ref = [r for r in load_lines(manifest) if r["split"] == split]
    if not ref or not files:
        raise ValueError("Cohorte ou prédictions absentes")
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    summary = {}
    import csv

    for name, path in files.items():
        raw = load_lines(path)
        pred = {key(p): p for p in raw}
        if len(raw) != len(pred) or set(pred) != {key(r) for r in ref}:
            raise ValueError(f"{name}: cohortes différentes")
        if any(
            p.get("manifest_sha256") != expected_hash or p["split"] != split
            for p in raw
        ):
            raise ValueError("Version ou partition incohérente")
        metrics, errors = score(ref, pred)
        fingerprints = {p.get("weights_sha256") for p in raw}
        if len(fingerprints) > 1:
            raise ValueError(f"{name}: poids incohérents entre pages")
        metrics["weights_sha256"] = fingerprints.pop()
        for group in ["source", "data_kind", "language", "degradation", "template"]:
            metrics["by_" + group] = {
                g: score([r for r in ref if r.get(group) == g], pred)[0]
                for g in sorted({r[group] for r in ref if r.get(group)})
            }
        dump(target / (name + "-errors.json"), errors)
        summary[name] = metrics
    scalar = [
        k for k, v in next(iter(summary.values())).items() if not isinstance(v, dict)
    ]
    with (target / "comparison.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, ["model", *scalar])
        writer.writeheader()
        for name, m in summary.items():
            writer.writerow(dict(model=name, **{k: m[k] for k in scalar}))
    fig, ax = plt.subplots()
    points = [
        (m["p50_ms"], m["f1"], name)
        for name, m in summary.items()
        if m["f1"] is not None
    ]
    for x, y, name in points:
        ax.scatter(x, y)
        ax.annotate(name, (x, y))
    front = [
        (x, y, n)
        for x, y, n in sorted(points)
        if not any(x2 <= x and y2 >= y and (x2 < x or y2 > y) for x2, y2, _ in points)
    ]
    ax.plot([x for x, _, _ in front], [y for _, y, _ in front], linestyle=":")
    ax.set(xlabel="Latence médiane par page (ms)", ylabel="Micro-F1 des champs")
    fig.tight_layout()
    fig.savefig(target / "pareto.png")
    plt.close(fig)
    result = dict(
        split=split,
        manifest_sha256=expected_hash,
        pareto=[n for _, _, n in front],
        models=summary,
    )
    dump(target / "comparison.json", result)
    return result


def fit_calibration(ref, raw):
    """Validation-only threshold maximizing F1 of accepting correct field candidates."""
    if any(r["split"] != "validation" for r in [*ref, *raw]):
        raise ValueError("Calibration réservée à la validation")
    ref = {key(r): r for r in ref}
    records = defaultdict(list)
    for p in raw:
        r = ref[key(p)]
        if "kie" not in r.get("tasks", ["kie"]):
            continue
        for k, v in p["fields"].items():
            if k not in r.get("supervised_fields", r["fields"]):
                continue
            scores = p.get("scores", {})
            confidence = (
                scores.get(k)
                if isinstance(scores, dict)
                else (statistics.mean(scores) if scores else None)
            )
            if confidence is not None:
                records[k].append(
                    (confidence, k in r["fields"] and equal(k, v, r["fields"][k]))
                )
    rules = {}
    for k, entries in records.items():
        pos = sum(hit for _, hit in entries)
        tp = accepted = 0
        best = 0
        if not pos or pos == len(entries):
            continue  # Cannot identify a rejection boundary.
        from itertools import groupby

        for threshold, group in groupby(
            sorted(entries, reverse=True), key=lambda x: x[0]
        ):
            for _, hit in group:
                tp += hit
                accepted += 1
            f = 2 * tp / (accepted + pos)
            if f > best:
                best = f
                rules[k] = dict(
                    min_score=threshold,
                    precision=tp / accepted,
                    support=accepted,
                    n=len(entries),
                )
    return rules
