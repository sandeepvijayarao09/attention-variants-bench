"""Attention export + tiny HTTP server for the token-attention visualizer (viz/index.html)."""
from __future__ import annotations

import json
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import torch

from .etl import load_tokenizer
from .model import GPT, ModelConfig

ROOT = Path(__file__).resolve().parents[2]
VIZ_HTML = ROOT / "docs" / "viz" / "index.html"


def load_model(ckpt: Path, device: str = "cpu") -> GPT:
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig(**blob["config"])
    m = GPT(cfg)
    m.load_state_dict(blob["model"])
    return m.to(device).eval()


@torch.no_grad()
def attention_for(model: GPT, tok, prompt: str, max_tokens: int = 64, decimals: int = 3) -> dict:
    enc = tok.encode(prompt)
    ids = enc.ids[:max_tokens]
    if not ids:
        raise ValueError("empty prompt")
    tokens = [tok.decode([i]) for i in ids]
    x = torch.tensor([ids])
    _, _, w = model(x, return_weights=True)  # [1, L, H, T, T]
    w = w[0].float().round(decimals=decimals)
    return {"tokens": tokens, "ids": ids, "variant": model.cfg.variant, "window": model.cfg.window,
            "n_layer": model.cfg.n_layer, "n_head": model.cfg.n_head, "n_kv_head": model.cfg.n_kv_head,
            "attn": w.tolist()}


def export_samples(ckpts: dict[str, Path], tokenizer: Path, prompts: list[str], out: Path) -> Path:
    tok = load_tokenizer(tokenizer)
    data = {"prompts": prompts, "models": {}}
    for name, ck in ckpts.items():
        m = load_model(ck)
        data["models"][name] = [attention_for(m, tok, p) for p in prompts]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    return out


def serve(ckpts: dict[str, Path], tokenizer: Path, host: str = "127.0.0.1", port: int = 8765):
    tok = load_tokenizer(tokenizer)
    models = {k: load_model(v) for k, v in ckpts.items()}

    @lru_cache(maxsize=256)
    def cached(name: str, prompt: str) -> str:
        return json.dumps(attention_for(models[name], tok, prompt), separators=(",", ":"))

    class H(BaseHTTPRequestHandler):
        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                return self._send(200, VIZ_HTML.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/models":
                return self._send(200, json.dumps(sorted(models)).encode(), "application/json")
            if u.path == "/api/attention":
                q = parse_qs(u.query)
                name = q.get("model", [next(iter(models))])[0]
                prompt = q.get("prompt", [""])[0][:2000]
                if name not in models:
                    return self._send(404, b'{"error":"unknown model"}', "application/json")
                try:
                    return self._send(200, cached(name, prompt).encode(), "application/json")
                except ValueError as e:
                    return self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")
            return self._send(404, b"not found", "text/plain")

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer((host, port), H)
    print(f"visualizer on http://{host}:{port}/  models={sorted(models)}")
    srv.serve_forever()
