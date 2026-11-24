"""Library verifier sidecar: how well does a page support a statement?

POST /verify  {"pairs": [{"claim": "...", "evidence": "..."}, ...]}
           -> {"scores": [p_supported, ...], "model": "...", "ms": 123}
GET  /health -> {"ok": true, "model": "..."}

Runs MiniCheck-RoBERTa-Large (a purpose-built fact-checking classifier) on the
CPU, so it never competes for GPU memory. Binds to loopback only. Request
contents are never logged. torch/transformers are imported lazily, on first use.

Env (all optional):
  LIBRARY_VERIFIER_MODEL    default lytang/MiniCheck-RoBERTa-Large
  LIBRARY_VERIFIER_PORT     default 11440
  LIBRARY_VERIFIER_THREADS  default 6   (CPU threads for inference)
"""
from __future__ import annotations

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = os.environ.get("LIBRARY_VERIFIER_MODEL") or "lytang/MiniCheck-RoBERTa-Large"
PORT = int(os.environ.get("LIBRARY_VERIFIER_PORT") or 11440)
THREADS = int(os.environ.get("LIBRARY_VERIFIER_THREADS") or 6)
MAX_PAIRS, MAX_EVIDENCE, MAX_CLAIM, MAX_BODY, BATCH = 64, 6000, 1000, 1_000_000, 8

_lock = threading.Lock()
_state: dict = {}


def _load() -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(THREADS)
    _state["torch"] = torch
    _state["tok"] = AutoTokenizer.from_pretrained(MODEL)
    _state["model"] = AutoModelForSequenceClassification.from_pretrained(
        MODEL, use_safetensors=True).eval()


def score_pairs(pairs: list[dict]) -> list[float]:
    """P(claim is supported by evidence) for each pair, in order."""
    with _lock:
        if not _state:
            _load()
        torch, tok, model = _state["torch"], _state["tok"], _state["model"]
        out: list[float] = []
        for i in range(0, len(pairs), BATCH):
            chunk = pairs[i:i + BATCH]
            enc = tok([p["evidence"] for p in chunk], [p["claim"] for p in chunk],
                      truncation="only_first", max_length=512, padding=True,
                      return_tensors="pt")
            with torch.no_grad():
                probs = torch.softmax(model(**enc).logits, dim=-1)[:, 1]
            out.extend(float(x) for x in probs)
        return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):                                   # noqa: N802
        if self.path == "/health":
            self._send(200, {"ok": True, "model": MODEL})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):                                  # noqa: N802
        if self.path != "/verify":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._send(413, {"error": "bad body size"})
            pairs = json.loads(self.rfile.read(n)).get("pairs")
            if (not isinstance(pairs, list) or not pairs or len(pairs) > MAX_PAIRS or not all(
                    isinstance(p, dict) and isinstance(p.get("claim"), str)
                    and isinstance(p.get("evidence"), str) for p in pairs)):
                return self._send(400, {"error": "expected 1-%d {claim, evidence} pairs" % MAX_PAIRS})
            pairs = [{"claim": p["claim"][:MAX_CLAIM], "evidence": p["evidence"][:MAX_EVIDENCE]}
                     for p in pairs]
            t = time.time()
            scores = score_pairs(pairs)
            self._send(200, {"scores": scores, "model": MODEL,
                             "ms": int((time.time() - t) * 1000)})
        except json.JSONDecodeError:
            self._send(400, {"error": "invalid JSON"})
        except Exception as e:                           # never leak request text
            self._send(500, {"error": type(e).__name__})

    def log_message(self, *a):                          # silence default access log
        pass


def main() -> None:
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"library-verifier listening on 127.0.0.1:{PORT} model={MODEL}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
