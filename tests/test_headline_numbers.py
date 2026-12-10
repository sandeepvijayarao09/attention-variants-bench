"""README/RESULTS headline numbers match the committed results files (no training or benchmarking)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
RESULTS = (ROOT / "RESULTS.md").read_text()
SUMMARY = json.loads((ROOT / "results/summary.json").read_text())
TRAIN = SUMMARY["training"]
BENCH = {(r["variant"], r["impl"], r["compile"], r["seq_len"]): r for r in SUMMARY["bench"]}
MANIFEST = json.loads((ROOT / "results/etl_manifest.json").read_text())


def test_val_loss_and_ci_in_readme():
    for v in ("mha", "gqa", "swa"):
        s = TRAIN[v]
        assert f"{s['val_loss_mean']:.3f} ± {s['val_loss_ci95']:.3f}" in README


def test_t2048_kernel_numbers():
    mha, gqa, swa = (BENCH[("mha", "sdpa", False, 2048)], BENCH[("gqa", "sdpa", False, 2048)],
                     BENCH[("swa", "chunked", False, 2048)])
    for r in (mha, gqa, swa):
        assert f"{r['ms']:.1f}" in README
    assert f"{mha['ms'] / swa['ms']:.2f}x" in README
    saved = 100 * (1 - swa["activation_bytes"] / mha["activation_bytes"])
    assert f"-{saved:.0f}%" in README
    assert f"{mha['activation_bytes'] / 2**20:.0f} MiB" in README
    assert f"{swa['activation_bytes'] / 2**20:.0f} MiB" in README


def test_kv_cache_ratios():
    mha = BENCH[("mha", "sdpa", False, 2048)]["kv_cache_bytes_fp16"]
    assert mha / BENCH[("gqa", "sdpa", False, 2048)]["kv_cache_bytes_fp16"] == 4
    assert mha / BENCH[("swa", "chunked", False, 2048)]["kv_cache_bytes_fp16"] == 32


def test_etl_stats():
    st = MANIFEST["stats"]
    assert f"{st['docs_kept']:,} kept" in README
    assert f"{st['tokens_train']:,} / {st['tokens_val']:,}" in RESULTS
    assert f"{MANIFEST['seconds']} s" in README and f"{MANIFEST['seconds']} s" in RESULTS
