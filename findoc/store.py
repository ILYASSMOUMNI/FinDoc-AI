"""Single-host queue and audit log. Claim and review operations are transactional."""

import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from pathlib import Path
from datetime import date
from findoc.core import FIELDS, canonical, money, validate


def root():
    return Path(os.getenv("FINDOC_HOME", ".runtime/app")).resolve()


@contextmanager
def instance_lock():
    root().mkdir(parents=True, exist_ok=True)
    stream = (root() / "instance.lock").open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        stream.close()
        raise RuntimeError(
            "Une instance traite déjà ce répertoire FINDOC_HOME"
        ) from exc
    try:
        yield
    finally:
        stream.close()


@contextmanager
def db():
    conn = sqlite3.connect(root() / "findoc.db", timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def initialize():
    root().mkdir(parents=True, exist_ok=True)
    with db() as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript("""
        CREATE TABLE IF NOT EXISTS documents(
          id INTEGER PRIMARY KEY, digest TEXT NOT NULL, name TEXT NOT NULL, mode TEXT NOT NULL,
          created TEXT DEFAULT CURRENT_TIMESTAMP, status TEXT NOT NULL, version INTEGER DEFAULT 0,
          result TEXT, error TEXT, total_minor INTEGER, currency TEXT, supplier TEXT, issued TEXT,
          UNIQUE(digest,mode));
        CREATE TABLE IF NOT EXISTS uploads(digest TEXT PRIMARY KEY, content BLOB NOT NULL);
        CREATE INDEX IF NOT EXISTS jobs ON documents(status,id);
        CREATE INDEX IF NOT EXISTS amounts ON documents(status,currency,supplier,issued);
        CREATE TABLE IF NOT EXISTS annotations(id INTEGER PRIMARY KEY, doc_id INTEGER, version INTEGER,
          created TEXT DEFAULT CURRENT_TIMESTAMP, fields TEXT, prior_fields TEXT, UNIQUE(doc_id,version));
        CREATE TABLE IF NOT EXISTS statement_annotations(doc_id INTEGER, version INTEGER,
          created TEXT DEFAULT CURRENT_TIMESTAMP, tables_json TEXT, prior_tables_json TEXT, PRIMARY KEY(doc_id,version));
        CREATE VIRTUAL TABLE IF NOT EXISTS pages USING fts5(doc_id UNINDEXED, page UNINDEXED, body);
        CREATE TABLE IF NOT EXISTS embeddings(model TEXT, fingerprint TEXT, vector BLOB,
          PRIMARY KEY(model,fingerprint));
        CREATE TABLE IF NOT EXISTS cached_pages(cache_key TEXT PRIMARY KEY, payload TEXT);
        """)
        c.execute("UPDATE documents SET status='queued' WHERE status='processing'")


def submit(name, mode, content):
    if mode not in {"fast", "balanced", "high"}:
        raise ValueError("Mode inconnu")
    if not content.startswith(
        (
            b"%PDF-",
            b"\x89PNG\r\n\x1a\n",
            b"\xff\xd8\xff",
            b"RIFF",
            b"II*\x00",
            b"MM\x00*",
        )
    ):
        raise ValueError("Fichier PDF ou image attendu")
    fingerprint = hashlib.sha256(content).hexdigest()
    with db() as c:
        c.execute("INSERT OR IGNORE INTO uploads VALUES(?,?)", (fingerprint, content))
        c.execute(
            "INSERT INTO documents(digest,name,mode,status) VALUES(?,?,?,'queued') ON CONFLICT(digest,mode) DO UPDATE SET status='queued', error=NULL WHERE status='failed'",
            (fingerprint, name, mode),
        )
        return c.execute(
            "SELECT id FROM documents WHERE digest=? AND mode=?", (fingerprint, mode)
        ).fetchone()[0]


def cached_ocr(identity, number, image, preprocess):
    from findoc.ocr import executable, languages, recognize

    binary = Path(executable())
    key = json.dumps(
        [
            identity,
            number,
            preprocess,
            sorted(languages()),
            str(binary),
            binary.stat().st_mtime_ns,
            "ocr-v1",
        ]
    )
    with db() as c:
        hit = c.execute(
            "SELECT payload FROM cached_pages WHERE cache_key=?", (key,)
        ).fetchone()
    if hit:
        page = json.loads(hit[0])
        if page.get("orientation"):
            image = image.rotate(-page["orientation"], expand=True, fillcolor="white")
        return image, page
    image, page = recognize(image, preprocess=preprocess)
    with db() as c:
        c.execute(
            "INSERT OR IGNORE INTO cached_pages VALUES(?,?)", (key, json.dumps(page))
        )
    return image, page


def reprocess(doc_id, version):
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute(
            "SELECT status,version FROM documents WHERE id=?", (doc_id,)
        ).fetchone()
        if not row:
            raise KeyError(doc_id)
        if row["version"] != version or row["status"] not in {"review", "failed"}:
            raise RuntimeError(
                "Seuls les documents à vérifier ou en échec peuvent être relancés. Rechargez le document."
            )
        c.execute(
            "UPDATE documents SET status='queued',error=NULL,version=version+1 WHERE id=?",
            (doc_id,),
        )


def work_once():
    from findoc.pipeline import process

    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        job = c.execute(
            "SELECT id,mode,digest FROM documents WHERE status='queued' ORDER BY id LIMIT 1"
        ).fetchone()
        if not job:
            return False
        c.execute("UPDATE documents SET status='processing' WHERE id=?", (job["id"],))
        content = c.execute(
            "SELECT content FROM uploads WHERE digest=?", (job["digest"],)
        ).fetchone()[0]
    try:
        with tempfile.TemporaryDirectory(dir=root()) as tmp:
            path = Path(tmp) / "upload"
            path.write_bytes(content)
            del content
            result = process(path, job["mode"], cache_identity=job["digest"])
        with db() as c:
            if result.get("kind") != "financial_statement":
                append_invoice_risk(c, result, job["digest"])
            c.execute(
                "UPDATE documents SET result=?,status='review',version=version+1 WHERE id=?",
                (json.dumps(result, ensure_ascii=False), job["id"]),
            )
            c.execute("DELETE FROM pages WHERE doc_id=?", (job["id"],))
            c.executemany(
                "INSERT INTO pages(doc_id,page,body) VALUES(?,?,?)",
                [(job["id"], p["page"], p["text"]) for p in result["pages"]],
            )
    except Exception as exc:
        with db() as c:
            c.execute(
                "UPDATE documents SET status='failed',error=? WHERE id=?",
                (str(exc)[:500], job["id"]),
            )
    return True


def append_invoice_risk(conn, result, fingerprint):
    from findoc.risk import assess

    fields = result["fields"]
    history = [
        (
            date.fromisoformat(row[0]).toordinal(),
            row[1] / 100,
            json.loads(row[2])["fields"].get("invoice_number"),
        )
        for row in conn.execute(
            "SELECT issued,total_minor,result FROM documents WHERE status='verified' AND supplier=? AND currency=? AND issued<=? AND digest<>? GROUP BY digest",
            (
                fields.get("supplier"),
                fields.get("currency"),
                fields.get("date", ""),
                fingerprint,
            ),
        )
    ]
    try:
        result["risk"] = assess(fields, history)
        if result["risk"].get("flagged"):
            result["issues"].append(
                "Signal de reconstruction à examiner · "
                + result["risk"]["largest_residual"]
            )
        if "duplicate_number" in result["risk"]["signals"]:
            result["issues"].append("Numéro déjà utilisé pour ce fournisseur")
    except (ImportError, ValueError, RuntimeError, OSError):
        result["issues"].append("Détecteur d’anomalies optionnel indisponible")


def media_type(header):
    if header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "image/webp"
    for signature, mime in (
        (b"%PDF-", "application/pdf"),
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"\xff\xd8\xff", "image/jpeg"),
        (b"II*\x00", "image/tiff"),
        (b"MM\x00*", "image/tiff"),
    ):
        if header.startswith(signature):
            return mime
    return "application/octet-stream"


def one(doc_id):
    with db() as c:
        row = c.execute(
            "SELECT d.id,d.name,d.mode,d.status,d.version,d.created,d.result,d.error, "
            "substr(u.content, 1, 12) AS header FROM documents d "
            "JOIN uploads u ON u.digest=d.digest WHERE d.id=?",
            (doc_id,),
        ).fetchone()
    if not row:
        raise KeyError(doc_id)
    obj = dict(row)
    obj["media_type"] = media_type(obj.pop("header"))
    obj["result"] = json.loads(obj["result"]) if obj["result"] else None
    return obj


def listing(offset, limit):
    with db() as c:
        items = c.execute(
            "SELECT id,name,mode,status,created,version FROM documents ORDER BY id DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
        return {
            "items": [dict(x) for x in items],
            "total": c.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
        }


def original(doc_id):
    with db() as c:
        row = c.execute(
            "SELECT u.content FROM documents d JOIN uploads u ON u.digest=d.digest WHERE d.id=?",
            (doc_id,),
        ).fetchone()
    if row is None:
        raise KeyError(doc_id)
    return row["content"]


def verify(doc_id, fields, version, tables=None):
    with db() as c:
        c.execute("BEGIN IMMEDIATE")
        row = c.execute(
            "SELECT result,version,status,digest FROM documents WHERE id=?", (doc_id,)
        ).fetchone()
        if not row:
            raise KeyError(doc_id)
        if version != row["version"] or row["status"] not in {"review", "verified"}:
            raise RuntimeError(
                "La version du document a changé. Rechargez le document."
            )
        res = json.loads(row["result"])
        if res.get("kind") == "financial_statement":
            from findoc.statements import review_tables, statement_issues

            reviewed = review_tables(res["tables"], tables)
            c.execute(
                "INSERT INTO statement_annotations(doc_id,version,tables_json,prior_tables_json) VALUES(?,?,?,?)",
                (doc_id, version + 1, json.dumps(reviewed), json.dumps(res["tables"])),
            )
            res.update(tables=reviewed, issues=statement_issues(reviewed))
            c.execute(
                "UPDATE documents SET status='verified',version=version+1,result=?,total_minor=NULL,currency=NULL,supplier=NULL,issued=NULL WHERE id=?",
                (json.dumps(res), doc_id),
            )
            return
        if (
            not isinstance(fields, dict)
            or set(fields) - set(FIELDS)
            or any(not isinstance(v, str) or len(v) > 512 for v in fields.values())
        ):
            raise ValueError("Schéma des champs invalide")
        fields = {k: canonical(k, v) for k, v in fields.items() if v.strip()}
        issues = validate(fields)
        if issues:
            raise ValueError(" · ".join(issues))
        c.execute(
            "INSERT INTO annotations(doc_id,version,fields,prior_fields) VALUES(?,?,?,?)",
            (doc_id, version + 1, json.dumps(fields), json.dumps(res["fields"])),
        )
        res["extraction_issues"] = res.get("extraction_issues", res["issues"])
        for field, source in list(res.get("sources", {}).items()):
            if source.get("formula") and res["fields"].get(field) != fields.get(field):
                del res["sources"][field]
        res.update(fields=fields, issues=[])
        c.execute(
            "UPDATE documents SET status='verified',version=version+1,result=?,total_minor=?,currency=?,supplier=?,issued=? WHERE id=?",
            (
                json.dumps(res),
                int(money(fields["total"]) * 100),
                fields["currency"],
                fields.get("supplier"),
                fields.get("date"),
                doc_id,
            ),
        )
