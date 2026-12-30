#!/usr/bin/env python3
"""Tiny local OpenAI-compatible /v1/embeddings daemon (127.0.0.1)."""
from __future__ import annotations
import argparse, json, logging, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
logging.getLogger("fastembed").setLevel(logging.ERROR)

MODEL_NAME = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
_embedder = None

def get_embedder():
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding
        _embedder = TextEmbedding(model_name=MODEL_NAME)
    return _embedder

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self._send(200, {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "local"}]})
        elif self.path.rstrip("/") == "/health":
            self._send(200, {"status": "ok", "model": MODEL_NAME})
        else:
            self._send(404, {"error": {"message": "not found"}})
    def do_POST(self):
        if self.path.rstrip("/") not in ("/v1/embeddings", "/embeddings"):
            self._send(404, {"error": {"message": "not found"}})
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n) or b"{}")
            inp = req.get("input", "")
            if isinstance(inp, str):
                texts = [inp]
            elif isinstance(inp, list):
                texts = [str(x) for x in inp]
            else:
                texts = [str(inp)]
            vecs = [list(map(float, v)) for v in get_embedder().embed(texts)]
            data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)]
            self._send(200, {"object": "list", "data": data, "model": req.get("model", MODEL_NAME),
                             "usage": {"prompt_tokens": sum(len(t.split()) for t in texts), "total_tokens": sum(len(t.split()) for t in texts)}})
        except Exception as e:
            self._send(500, {"error": {"message": str(e), "type": "embedding_error"}})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    get_embedder()  # warm model before serving
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"embedding server ready on http://{args.host}:{args.port}/v1 model={MODEL_NAME}", flush=True)
    srv.serve_forever()

if __name__ == "__main__":
    main()
