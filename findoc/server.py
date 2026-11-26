"""Local single-user workbench. Use a TLS/authenticating proxy for remote access."""

import argparse
import hmac
import json
import mimetypes
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from findoc import store
from findoc.retrieval import ask

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 24 * 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, typ="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", typ)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'",
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def dispatch(self):
        path = urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(path.query).items()}
        host = self.headers.get("Host", "")
        if host not in self.server.allowed_hosts or (
            self.headers.get("Origin")
            and self.headers["Origin"] not in {"http://" + host, "https://" + host}
        ):
            return self.reply(403, {"error": "Origine refusée"})
        token = self.server.token
        if token and not hmac.compare_digest(
            "Bearer " + token, self.headers.get("Authorization", "")
        ):
            return self.reply(401, {"error": "Authentification requise"})
        if self.command == "GET":
            if path.path in {"/", "/static/app.js", "/static/styles.css"}:
                file = STATIC / (
                    "index.html" if path.path == "/" else path.path.rsplit("/", 1)[1]
                )
                return self.reply(
                    200,
                    file.read_bytes(),
                    mimetypes.guess_type(file)[0] + "; charset=utf-8",
                )
            if path.path == "/api/health":
                from findoc.ocr import languages
                from findoc.pipeline import active_policy

                try:
                    langs = sorted(languages())
                except (OSError, RuntimeError):
                    langs = []
                policy = active_policy()
                models = {
                    spec["name"]: Path(spec["path"]).is_dir()
                    for route in policy.get("modes", {}).values()
                    for slot, spec in route.items()
                    if slot in {"primary", "secondary"} and "name" in spec
                }
                alive = sum(t.is_alive() for t in self.server.worker_threads)
                return self.reply(
                    200,
                    {
                        "status": "ok"
                        if alive and langs and all(models.values())
                        else "degraded",
                        "workers": alive,
                        "tesseract_languages": langs,
                        "model_directories": models,
                    },
                )
            if path.path == "/api/documents":
                return self.reply(
                    200,
                    store.listing(
                        max(0, int(query.get("offset", 0))),
                        max(1, min(100, int(query.get("limit", 25)))),
                    ),
                )
            if match := re.fullmatch(r"/api/documents/(\d+)", path.path):
                return self.reply(200, store.one(int(match[1])))
            if path.path == "/api/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = None
                for _ in range(20):
                    with store.db() as c:
                        state = [
                            tuple(r)
                            for r in c.execute(
                                "SELECT status,count(*),sum(version),max(id) FROM documents GROUP BY status"
                            )
                        ]
                    if state != last:
                        self.wfile.write(
                            b"data: " + json.dumps(state).encode() + b"\n\n"
                        )
                        self.wfile.flush()
                        last = state
                    time.sleep(1)
                return
        elif self.command == "POST":
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > (MAX_UPLOAD if path.path == "/api/documents" else 65536):
                return self.reply(413, {"error": "Taille de requête invalide"})
            body = self.rfile.read(n)
            if len(body) != n:
                raise ValueError("Transfert incomplet")
            if path.path == "/api/documents":
                name = (
                    query.get("name", "document")
                    .replace("\\", "/")
                    .rsplit("/", 1)[-1][:180]
                )
                doc_id = store.submit(name, query.get("mode", "balanced"), body)
                self.server.wake.set()
                return self.reply(202, {"id": doc_id})
            obj = json.loads(body)
            if not isinstance(obj, dict):
                raise ValueError("Objet JSON attendu")
            if match := re.fullmatch(r"/api/documents/(\d+)/verify", path.path):
                store.verify(int(match[1]), obj.get("fields"), obj.get("version"))
                return self.reply(200, {"id": int(match[1])})
            if path.path == "/api/assistant":
                return self.reply(
                    200,
                    ask(
                        obj.get("question", ""),
                        obj.get("history", []),
                        obj.get("filters", {}),
                    ),
                )
        self.reply(404, {"error": "Ressource inconnue"})

    def handle_request(self):
        try:
            self.dispatch()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except KeyError:
            self.reply(404, {"error": "Document introuvable"})
        except (ValueError, TypeError, AttributeError) as exc:
            self.reply(400, {"error": str(exc)[:300]})
        except RuntimeError as exc:
            self.reply(409, {"error": str(exc)[:300]})
        except Exception:
            self.reply(500, {"error": "Erreur interne"})

    do_GET = do_POST = handle_request

    def log_message(self, format, *args):
        pass  # Avoid retaining filenames, queries or extracted financial data in access logs.


def serve(host="127.0.0.1", port=8765, workers=1):
    token = os.getenv("FINDOC_API_TOKEN")
    if host not in {"127.0.0.1", "localhost"} and not token:
        raise ValueError("FINDOC_API_TOKEN requis pour un service distant")
    server = ThreadingHTTPServer((host, port), Handler)
    server.allowed_hosts = {
        f"{h}:{server.server_port}"
        for h in {host, "localhost", "127.0.0.1", os.getenv("FINDOC_API_HOST", "")}
    }
    server.token = token
    server.wake = threading.Event()
    server.workers = workers
    store.initialize()
    stopped = threading.Event()

    def worker():
        while not stopped.is_set():
            if not store.work_once():
                server.wake.wait(1)
                server.wake.clear()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(workers)]
    server.worker_threads = threads
    for thread in threads:
        thread.start()
    print(f"FinDoc AI http://{host}:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    finally:
        stopped.set()
        server.wake.set()
        server.server_close()
        for thread in threads:
            thread.join()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    a = p.parse_args()
    with store.instance_lock():
        serve(a.host, a.port, a.workers)


if __name__ == "__main__":
    main()
