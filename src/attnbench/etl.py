"""Reproducible Wikipedia ETL: fetch -> clean -> dedupe (exact + MinHash near-dup) -> split -> BPE -> shards.

Shard format (see docs/design.md): each shard is a flat little-endian uint16 array of token ids, documents
separated by the ``<|eot|>`` id. ``manifest.json`` lists every shard with its token count and sha256, the
tokenizer hash, all filtering statistics and the exact source (dataset, config, first N articles).
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EOT = "<|eot|>"
DROP_SECTIONS = ("References", "External links", "See also", "Further reading", "Notes", "Bibliography",
                 "Sources", "Citations", "Footnotes")
_section_re = re.compile(r"^\s*(%s)\s*$" % "|".join(map(re.escape, DROP_SECTIONS)), re.M)
_ws_re = re.compile(r"[ \t\u00a0]+")
_nl_re = re.compile(r"\n{3,}")


# ----------------------------------------------------------------------------- extract

def fetch_wikipedia(n_docs: int, out: Path, config: str = "20231101.en") -> Path:
    """Stream the first ``n_docs`` articles of wikimedia/wikipedia (deterministic order) to JSONL."""
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", config, split="train", streaming=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for i, row in enumerate(ds):
            if i >= n_docs:
                break
            f.write(json.dumps({"id": row["id"], "title": row["title"], "text": row["text"]}) + "\n")
    return out


def read_jsonl(path: Path):
    with Path(path).open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# ----------------------------------------------------------------------------- transform

def clean(text: str) -> str:
    """NFKC-normalise, cut trailing reference-style sections, drop list/table debris, squash whitespace."""
    text = unicodedata.normalize("NFKC", text)
    m = _section_re.search(text)
    if m:
        text = text[: m.start()]
    lines = []
    for ln in text.split("\n"):
        ln = _ws_re.sub(" ", ln).strip()
        if not ln:
            lines.append("")
            continue
        # drop lines that are almost all punctuation/digits (table residue)
        alpha = sum(c.isalpha() for c in ln)
        if alpha < 0.5 * len(ln) and len(ln) > 3:
            continue
        lines.append(ln)
    text = "\n".join(lines)
    return _nl_re.sub("\n\n", text).strip()


def norm_for_hash(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def shingles(text: str, k: int = 5) -> set[str]:
    toks = norm_for_hash(text).split()
    if len(toks) < k:
        return {" ".join(toks)}
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


_P = (1 << 61) - 1


@dataclass
class MinHasher:
    num_perm: int = 64
    seed: int = 1234

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        self.a = rng.integers(1, _P, self.num_perm, dtype=np.uint64)
        self.b = rng.integers(0, _P, self.num_perm, dtype=np.uint64)

    def signature(self, sh: set[str]) -> np.ndarray:
        hv = np.fromiter((struct.unpack("<Q", hashlib.blake2b(s.encode(), digest_size=8).digest())[0] >> 3
                          for s in sh), dtype=np.uint64, count=len(sh))
        # universal hash family h(x) = (a*x + b) mod p; uint64 products wrap, which is fine for hashing
        ph = (hv[None, :] * self.a[:, None] + self.b[:, None]) % np.uint64(_P)
        return ph.min(axis=1)


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def dedupe(docs: list[dict], threshold: float = 0.8, bands: int = 16, num_perm: int = 64):
    """Exact (sha1 of normalised text) then near-duplicate removal via MinHash-LSH + verified Jaccard.
    Keeps the first occurrence. Returns kept docs and stats."""
    seen_exact: set[str] = set()
    mh = MinHasher(num_perm)
    rows = num_perm // bands
    buckets: dict[tuple, list[int]] = {}
    kept: list[dict] = []
    kept_sh: list[set] = []
    n_exact = n_near = 0
    for d in docs:
        h = hashlib.sha1(norm_for_hash(d["text"]).encode()).hexdigest()
        if h in seen_exact:
            n_exact += 1
            continue
        seen_exact.add(h)
        sh = shingles(d["text"])
        sig = mh.signature(sh)
        cands = set()
        keys = [(bi, sig[bi * rows:(bi + 1) * rows].tobytes()) for bi in range(bands)]
        for key in keys:
            cands.update(buckets.get(key, ()))
        if any(jaccard(sh, kept_sh[c]) >= threshold for c in cands):
            n_near += 1
            continue
        idx = len(kept)
        kept.append(d)
        kept_sh.append(sh)
        for key in keys:
            buckets.setdefault(key, []).append(idx)
    return kept, {"exact_duplicates": n_exact, "near_duplicates": n_near}


def split_of(doc_id: str, val_pct: int = 2) -> str:
    """Deterministic split by hashed id (stable when the corpus grows)."""
    v = int(hashlib.md5(str(doc_id).encode()).hexdigest(), 16) % 100
    return "val" if v < val_pct else "train"


# ----------------------------------------------------------------------------- tokenizer + load

def train_tokenizer(texts, vocab_size: int, out: Path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=[EOT], min_frequency=2,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer)
    tok.save(str(out))
    return tok


def load_tokenizer(path: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


def write_shards(ids_iter, out_dir: Path, prefix: str, shard_tokens: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    shards, buf, n = [], [], 0

    def flush():
        nonlocal buf, n
        if not buf:
            return
        arr = np.concatenate(buf).astype("<u2")
        name = f"{prefix}_{len(shards):04d}.bin"
        arr.tofile(out_dir / name)
        shards.append({"file": name, "tokens": int(arr.size),
                       "sha256": hashlib.sha256(arr.tobytes()).hexdigest()})
        buf, n = [], 0

    for ids in ids_iter:
        a = np.asarray(ids, dtype=np.uint16)
        buf.append(a)
        n += a.size
        if n >= shard_tokens:
            flush()
    flush()
    return shards


def run_etl(raw: Path, out_dir: Path, vocab_size: int = 8192, shard_tokens: int = 1_000_000,
            min_chars: int = 500, near_dup_threshold: float = 0.8, val_pct: int = 2) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_docs = list(read_jsonl(raw))
    stats = {"docs_in": len(raw_docs), "chars_in": sum(len(d["text"]) for d in raw_docs)}
    cleaned = []
    short = 0
    for d in raw_docs:
        t = clean(d["text"])
        if len(t) < min_chars:
            short += 1
            continue
        cleaned.append({**d, "text": t})
    stats["dropped_short"] = short
    kept, dd = dedupe(cleaned, threshold=near_dup_threshold)
    stats.update(dd)
    stats["docs_kept"] = len(kept)
    stats["chars_kept"] = sum(len(d["text"]) for d in kept)
    train = [d for d in kept if split_of(d["id"], val_pct) == "train"]
    val = [d for d in kept if split_of(d["id"], val_pct) == "val"]
    stats["docs_train"], stats["docs_val"] = len(train), len(val)

    tok_path = out_dir / "tokenizer.json"
    tok = train_tokenizer((d["text"] for d in train), vocab_size, tok_path)
    eot = tok.token_to_id(EOT)

    def ids(docs):
        for i in range(0, len(docs), 256):
            batch = tok.encode_batch([d["text"] for d in docs[i:i + 256]])
            for e in batch:
                yield e.ids + [eot]

    tr = write_shards(ids(train), out_dir, "train", shard_tokens)
    va = write_shards(ids(val), out_dir, "val", shard_tokens)
    stats["tokens_train"] = sum(s["tokens"] for s in tr)
    stats["tokens_val"] = sum(s["tokens"] for s in va)
    stats["chars_per_token"] = round(sum(len(d["text"]) for d in train) / max(1, stats["tokens_train"]), 3)
    manifest = {
        "format": "flat little-endian uint16 token ids; documents separated by <|eot|>",
        "source": {"raw": str(raw), "raw_sha256": hashlib.sha256(Path(raw).read_bytes()).hexdigest()},
        "params": {"vocab_size": vocab_size, "shard_tokens": shard_tokens, "min_chars": min_chars,
                   "near_dup_threshold": near_dup_threshold, "val_pct": val_pct, "minhash_perm": 64,
                   "lsh_bands": 16, "shingle_k": 5},
        "tokenizer": {"file": "tokenizer.json", "vocab_size": tok.get_vocab_size(), "eot_id": eot,
                      "sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest()},
        "stats": stats,
        "shards": {"train": tr, "val": va},
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_split(data_dir: Path, split: str) -> np.ndarray:
    data_dir = Path(data_dir)
    m = json.loads((data_dir / "manifest.json").read_text())
    arrs = [np.fromfile(data_dir / s["file"], dtype="<u2") for s in m["shards"][split]]
    return np.concatenate(arrs) if arrs else np.zeros(0, dtype=np.uint16)
