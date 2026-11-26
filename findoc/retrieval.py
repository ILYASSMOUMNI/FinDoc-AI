"""BM25, optional multilingual dense retrieval, RRF and cross-encoder reranking."""

import hashlib
import os
import re
from functools import lru_cache
from decimal import Decimal
import numpy as np
from findoc.core import words
from findoc.store import db, one


@lru_cache(maxsize=2)
def encoder(name, rerank=False):
    from sentence_transformers import CrossEncoder, SentenceTransformer

    cls = CrossEncoder if rerank else SentenceTransformer
    return cls(
        name, device=os.getenv("FINDOC_RAG_DEVICE", "cpu"), local_files_only=True
    )


def invoice_references(text):
    candidates = re.findall(r"\b[A-Za-z][A-Za-z0-9]*(?:[-/][A-Za-z0-9]+)+\b", text)
    return [v for v in dict.fromkeys(candidates) if any(c.isdigit() for c in v)]


def retrieve(question, filters=None, k=5):
    filters = filters or {}
    where = []
    params = []
    for key in ("id", "supplier", "currency"):
        if key in filters:
            where.append("d." + key + "=?")
            params.append(filters[key])
    references = invoice_references(question)
    if references:
        where.append(
            "("
            + " OR ".join("instr(lower(p.body),lower(?))>0" for _ in references)
            + ")"
        )
        params.extend(references)
    suffix = " AND " + " AND ".join(where) if where else ""
    base = (
        "SELECT p.rowid AS rid,p.body,p.page,d.id,d.name FROM pages p JOIN documents d ON d.id=p.doc_id WHERE 1=1"
        + suffix
    )
    query = " OR ".join('"' + t + '"' for t in words(question)[:32])
    if not query:
        return []
    with db() as c:
        lexical = [
            dict(x)
            for x in c.execute(
                base + " AND pages MATCH ? ORDER BY bm25(pages) LIMIT 30",
                [*params, query],
            )
        ]
        lists = [lexical]
        model = os.getenv("FINDOC_EMBEDDING")
        if model:
            enc = encoder(model)
            e5 = "e5" in model.lower()
            q = enc.encode(
                [("query: " if e5 else "") + question], normalize_embeddings=True
            )[0]
            top = []
            cursor = c.execute(base, params)
            while batch := cursor.fetchmany(64):
                texts = [r["body"] for r in batch]
                hashes = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
                vectors = {}
                for h in hashes:
                    hit = c.execute(
                        "SELECT vector FROM embeddings WHERE model=? AND fingerprint=?",
                        (model, h),
                    ).fetchone()
                    if hit:
                        vectors[h] = np.frombuffer(hit[0], dtype=np.float32)
                missing = {h: t for h, t in zip(hashes, texts) if h not in vectors}
                if missing:
                    emb = enc.encode(
                        [("passage: " if e5 else "") + t for t in missing.values()],
                        normalize_embeddings=True,
                    )
                    for h, v in zip(missing, emb):
                        vectors[h] = np.asarray(v, dtype=np.float32)
                    c.executemany(
                        "INSERT OR IGNORE INTO embeddings VALUES(?,?,?)",
                        [(model, h, vectors[h].tobytes()) for h in missing],
                    )
                top.extend(
                    (float(q @ vectors[h]), dict(row)) for h, row in zip(hashes, batch)
                )
                top = sorted(top, key=lambda p: -p[0])[:30]
            lists.append([row for _, row in top])
    pool = {}
    scores = {}
    for ranking in lists:
        for rank, row in enumerate(ranking, 1):
            rid = row["rid"]
            pool[rid] = row
            scores[rid] = scores.get(rid, 0) + 1 / (60 + rank)
    picked = [pool[rid] for rid in sorted(scores, key=scores.get, reverse=True)[:20]]
    reranker = os.getenv("FINDOC_RERANKER")
    if reranker and picked:
        vals = encoder(reranker, True).predict(
            [(question, row["body"]) for row in picked]
        )
        picked = [p for _, p in sorted(zip(vals, picked), key=lambda x: -float(x[0]))]
    return picked[:k]


def document_summary(doc):
    from findoc.invoice_completion import FIELD_LABELS

    result = doc["result"]
    fields = result.get("fields", {})
    status = "Vérifié" if doc["status"] == "verified" else "Extraction à vérifier"
    lines = [f"{doc['name']} · {status}"]
    pages = set()
    if fields:
        for key, label in FIELD_LABELS.items():
            if not fields.get(key):
                continue
            lines.append(f"{label.capitalize()} · {fields[key]}")
            page = result.get("sources", {}).get(key, {}).get("page")
            if page is not None:
                pages.add(page)
        lines.extend(result.get("issues", ())[:3])
    else:
        for page in result["pages"][:3]:
            text = " ".join(page["text"].split())
            if text:
                pages.add(page["page"])
                lines.append(f"Page {page['page']} · {text[:240]}")
        if not pages:
            lines.append("Aucun texte lisible dans ce document.")
    return {
        "answer": "\n".join(lines),
        "citations": [
            dict(id=doc["id"], name=doc["name"], page=page)
            for page in (sorted(pages) or [None])
        ],
    }


def ask(question, history=(), filters=None):
    filters = filters or {}
    if not isinstance(filters, dict) or set(filters) - {"id", "supplier", "currency"}:
        raise ValueError("Filtre financier inconnu")
    if not isinstance(history, (list, tuple)):
        raise ValueError("Historique de conversation invalide")
    question = question.strip()
    if not question or len(question) > 1500:
        raise ValueError("Question vide ou trop longue")
    if filters.keys() == {"id"} and " ".join(words(question)) in {
        "résume ce document",
        "summarize this document",
    }:
        doc = one(filters["id"])
        if doc["status"] not in {"review", "verified"} or not doc["result"]:
            return {
                "answer": "Le document est encore en cours de traitement.",
                "citations": [],
            }
        if doc["result"].get("kind") != "financial_statement":
            return document_summary(doc)
        question = "Résume cet état financier"
    lookup = re.fullmatch(
        r"(?:(?:quel est le|quelle est la|what is the) )?(total ht|subtotal|tva|vat|total ttc|total) (?:de la facture|for invoice|of invoice) ([\w/-]+)\s*[?.!]?",
        question,
        re.I,
    )
    if lookup:
        field = {
            "total ht": "subtotal",
            "subtotal": "subtotal",
            "tva": "vat",
            "vat": "vat",
        }.get(lookup[1].lower(), "total")
        clauses = [
            "n=1",
            "json_extract(result,'$.fields.invoice_number')=? COLLATE NOCASE",
        ]
        params = [lookup[2]]
        for column in ("id", "supplier", "currency"):
            if column in filters:
                clauses.append(column + "=?")
                params.append(filters[column])
        sql = "WITH v AS (SELECT *,row_number() OVER(PARTITION BY digest ORDER BY id DESC) AS n FROM documents WHERE status='verified' AND total_minor IS NOT NULL) "
        with db() as c:
            matches = c.execute(
                sql
                + "SELECT id,name,currency,result,json_extract(result,?) AS amount FROM v WHERE "
                + " AND ".join(clauses),
                ["$.fields." + field, *params],
            ).fetchall()
        citations = [
            dict(id=r["id"], name=r["name"], page=json_page(r["result"], field))
            for r in matches
        ]
        if len(matches) != 1:
            return {
                "answer": "Plusieurs factures vérifiées portent ce numéro."
                if matches
                else "Aucune facture vérifiée avec ce numéro.",
                "citations": citations,
            }
        match = matches[0]
        if match["amount"] is None:
            label = {"vat": "Le montant de TVA", "subtotal": "Le total HT"}[field]
            return {
                "answer": f"{label} est absent de la fiche vérifiée de cette facture.",
                "citations": citations,
            }
        return {
            "answer": f"{match['amount']} {match['currency']}",
            "citations": citations,
        }
    # Deliberately narrow aggregate grammar: unknown qualifiers must never silently broaden a sum.
    aggregate = re.fullmatch(
        r"(?:total(?: des factures(?: vérifiées)?)?|somme des factures|nombre de factures|sum of (?:verified )?invoices|invoice count)(?: (?:en|in) (MAD|EUR|USD|GBP|CAD|MYR|IDR))?[?.!]?",
        question,
        re.I,
    )
    if aggregate:
        where = ["status='verified'"]
        params = []
        scoped = dict(filters)
        if aggregate[1]:
            scoped["currency"] = aggregate[1].upper()
        for key in ("id", "supplier", "currency"):
            if key in scoped:
                where.append(key + "=?")
                params.append(scoped[key])
        # Multiple extraction modes of the same file represent one invoice.
        sql = "WITH v AS (SELECT *,row_number() OVER(PARTITION BY digest ORDER BY id DESC) AS n FROM documents WHERE status='verified' AND total_minor IS NOT NULL) "
        clause = " FROM v WHERE n=1 AND " + " AND ".join(where)
        with db() as c:
            line = c.execute(
                sql
                + "SELECT currency,SUM(total_minor),COUNT(*)"
                + clause
                + " GROUP BY currency ORDER BY currency",
                params,
            )
            count = question.casefold().startswith(("nombre", "invoice count"))
            parts = [
                f"{r[2]} facture(s) {r[0]}"
                if count
                else f"{Decimal(r[1]) / 100:.2f} {r[0]} ({r[2]} facture(s))"
                for r in line
            ]
            cited = []
            for row in c.execute(
                sql + "SELECT id,name,result" + clause + " ORDER BY id", params
            ):
                source = json_page(row["result"])
                cited.append(dict(id=row["id"], name=row["name"], page=source))
        return {
            "answer": " · ".join(parts)
            if parts
            else "Aucune facture vérifiée pour cette sélection.",
            "citations": cited,
        }
    from findoc.statement_qa import ask_statements

    statement_answer = ask_statements(question, history, filters)
    if statement_answer is not None:
        return statement_answer
    if re.search(
        r"\b(total|combien|somme|montant|average|sum|count|how much|moyenne)\b",
        question,
        re.I,
    ):
        return {
            "answer": "Les calculs disponibles portent sur les factures vérifiées. Demandez « total des factures en MAD » ou « nombre de factures ».",
            "citations": [],
        }
    previous = " ".join(
        str(item.get("content", item.get("text", "")))[:300]
        for item in history[-2:]
        if isinstance(item, dict) and item.get("role") == "user"
    )
    query = (
        question
        if invoice_references(question)
        else (previous + " " + question).strip()
    )
    hits = retrieve(query, filters)
    tokens = set(words(question))
    answer = []
    citations = []
    for row in hits:
        lines = [x.strip() for x in row["body"].splitlines() if x.strip()]
        best = max(lines, key=lambda s: len(tokens & set(words(s))), default="")
        if best:
            citations.append({k: row[k] for k in ("id", "name", "page")})
            answer.append(f"[{len(citations)}] {best[:450]}")
    return {
        "answer": "\n".join(answer)
        or "Aucun passage correspondant dans les documents traités.",
        "citations": citations,
    }


def json_page(data, field="total"):
    import json

    return json.loads(data).get("sources", {}).get(field, {}).get("page")
