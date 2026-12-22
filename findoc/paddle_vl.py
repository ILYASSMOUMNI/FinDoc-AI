"""Offline PaddleOCR-VL 1.5. One private llama.cpp worker per FinDoc process."""

import atexit
import base64
from functools import lru_cache
import http.client
import io
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import threading
import time

from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / ".runtime" / "paddle-vl"
SERVER = ROOT / "bin" / "llama-server.exe"
MODEL = ROOT / "PaddleOCR-VL-1.5.gguf"
PROJECTOR = ROOT / "PaddleOCR-VL-1.5-mmproj.gguf"
ENGINE = "PaddleOCR-VL 1.5"
IDLE_SECONDS = 600
_HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def available():
    try:
        return (
            SERVER.is_file()
            and MODEL.stat().st_size == 935768992
            and PROJECTOR.stat().st_size == 881770496
        )
    except OSError:
        return False


@lru_cache(maxsize=1)
def _gpu_index():
    result = subprocess.run(
        [SERVER, "--list-devices"],
        capture_output=True,
        timeout=15,
        creationflags=_HIDDEN,
        stdin=subprocess.DEVNULL,
    )
    listing = (result.stdout + result.stderr).decode("utf8", "replace")
    match = re.search(r"Vulkan(\d+):\s*NVIDIA", listing, re.I)
    return match[1] if match else None


def transcript(body):
    if not isinstance(body, str) or not body.strip():
        raise ValueError("Aucune transcription exploitable")
    lines = [re.sub(r"\s+", " ", line).strip() for line in body.splitlines()]
    return "\n".join(line for line in lines if line)


class Worker:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.timer = None
        self.ready = False

    def _request(self, payload=None):
        conn = http.client.HTTPConnection(
            "127.0.0.1", self.port, timeout=210 if payload else 2
        )
        try:
            conn.request(
                "POST" if payload else "GET",
                "/v1/chat/completions" if payload else "/health",
                json.dumps(payload) if payload else None,
                {
                    "Authorization": "Bearer " + self.token,
                    "Content-Type": "application/json",
                },
            )
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"PaddleOCR-VL HTTP {response.status}")
            return json.loads(response.read())
        except http.client.HTTPException as exc:
            raise RuntimeError("Réponse locale interrompue") from exc
        finally:
            conn.close()

    def _start(self):
        if not available():
            raise RuntimeError("PaddleOCR-VL non installé")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.token = secrets.token_urlsafe(32)
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_")}
        env["LLAMA_API_KEY"] = self.token
        args = [
            SERVER,
            "-m",
            MODEL,
            "--mmproj",
            PROJECTOR,
            "--offline",
            "--temp",
            "0",
            "--no-warmup",
            "-c",
            "4096",
            "-np",
            "1",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--no-ui",
            "--no-slots",
            "--no-cache-prompt",
            "--cache-ram",
            "0",
            "--sleep-idle-seconds",
            str(IDLE_SECONDS + 60),
        ]
        device = _gpu_index()
        if device is not None:
            env.setdefault("GGML_VK_VISIBLE_DEVICES", device)
            args.extend(["--device", "Vulkan0", "-ngl", "99"])
        self.proc = subprocess.Popen(
            args,
            env=env,
            creationflags=_HIDDEN,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 90
        while self.proc.poll() is None and time.monotonic() < deadline:
            try:
                if self._request().get("status") == "ok":
                    return
            except (OSError, RuntimeError):
                pass
            time.sleep(0.2)
        raise RuntimeError("Démarrage de PaddleOCR-VL impossible")

    def _infer(self, image, warmup):
        thumb = image.copy()
        thumb.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        thumb.save(buf, "PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(
            "ascii"
        )
        data = self._request(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": url}},
                            {"type": "text", "text": "OCR:"},
                        ],
                    }
                ],
                "temperature": 0,
                "max_tokens": 2 if warmup else 1600,
                "cache_prompt": False,
            }
        )
        try:
            choice = data["choices"][0]
            if warmup:
                return
            if choice["finish_reason"] != "stop":
                raise ValueError("Transcription incomplète")
            return transcript(choice["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Réponse inattendue de PaddleOCR-VL") from exc

    def run(self, image=None):
        with self.lock:
            if self.timer:
                self.timer.cancel()
            try:
                if not self.proc or self.proc.poll() is not None:
                    self.ready = False
                    self._start()
                if image is None:
                    if not self.ready:
                        # Compile the same GPU kernels without sending a user document.
                        self._infer(Image.new("RGB", (1000, 1280), "white"), True)
                    result = None
                else:
                    result = self._infer(image, False)
                self.ready = True
                self.timer = threading.Timer(IDLE_SECONDS, self._expire)
                self.timer.daemon = True
                self.timer.start()
                return result
            except Exception:
                self._stop()
                raise

    def _stop(self):
        self.ready = False
        if self.timer:
            self.timer.cancel()
            self.timer = None
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.proc = None

    def _expire(self):
        with self.lock:
            if self.timer is threading.current_thread():
                self._stop()

    def close(self):
        with self.lock:
            self._stop()


_worker = Worker()
atexit.register(_worker.close)


def read(image):
    return _worker.run(image)


def prepare():
    _worker.run()


def ready():
    proc = _worker.proc
    return _worker.ready and proc is not None and proc.poll() is None
