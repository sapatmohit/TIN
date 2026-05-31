#!/usr/bin/env python3
"""
Model Download Agent — downloads BGE models required by TIN pipeline.
Run independently before the main pipeline for first-time setup.

Usage:
    python scripts/download_models.py              # download both models
    python scripts/download_models.py --reranker    # download reranker only
    python scripts/download_models.py --embedder    # download embedder only
    python scripts/download_models.py --status      # check cache status
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import STAGE1_MODEL, STAGE2_MODEL


CACHE_DIR = os.path.expanduser("~/.cache/huggingface/hub")


def _cache_path(model_name: str) -> str:
    safe = model_name.replace("/", "--")
    return os.path.join(CACHE_DIR, f"models--{safe}")


WEIGHT_FILES = {"model.safetensors", "pytorch_model.bin", "model.onnx_data"}


def _has_complete_weights(model_dir: str) -> tuple[bool, str, float]:
    """Check if any weight file is fully downloaded (>100MB and not incomplete)."""
    for root, _, files in os.walk(model_dir):
        for fname in files:
            fpath = os.path.join(root, fname)
            if not os.path.isfile(fpath):
                continue
            # Skip incomplete downloads
            if fname.endswith(".incomplete"):
                continue
            base = fname.replace(".incomplete", "")
            if base in WEIGHT_FILES or any(w in fname for w in WEIGHT_FILES):
                size_mb = os.path.getsize(fpath) / (1024 * 1024)
                if size_mb > 100:
                    return True, fname, size_mb
    return False, "", 0.0


def check_cached(model_name: str) -> tuple[bool, str]:
    model_dir = _cache_path(model_name)
    if not os.path.exists(model_dir):
        return False, "not cached (0 MB)"

    ok, fname, size_mb = _has_complete_weights(model_dir)
    if ok:
        return True, f"complete ({size_mb:.0f} MB via {fname})"

    # Calculate total cached size
    total_mb = 0.0
    has_incomplete = False
    for root, _, files in os.walk(model_dir):
        for f in files:
            fpath = os.path.join(root, f)
            if not os.path.isfile(fpath):
                continue
            total_mb += os.path.getsize(fpath)
            if f.endswith(".incomplete"):
                has_incomplete = True
    total_mb /= 1024 * 1024

    if total_mb < 1:
        return False, "not cached"

    suffix = " (download in progress)" if has_incomplete else ""
    return False, f"partial ({total_mb:.0f} MB{suffix})"

MODEL_SIZES = {
    STAGE1_MODEL: "~1.3 GB",
    STAGE2_MODEL: "~2.0 GB",
}

MODEL_DESCRIPTIONS = {
    STAGE1_MODEL: f"Embedding model (1024-dim vectors for FAISS)",
    STAGE2_MODEL: f"Cross-encoder reranker (precision second-stage)",
}


def download_model(model_name: str):
    cached, detail = check_cached(model_name)
    if cached:
        print(f"  ✓ {model_name} — already {detail}")
        return True

    size = MODEL_SIZES.get(model_name, "~? GB")
    desc = MODEL_DESCRIPTIONS.get(model_name, "")
    print(f"\n  Downloading {model_name} ({size})")
    if desc:
        print(f"    {desc}")
    print(f"    Target: {_cache_path(model_name)}")
    print()

    from huggingface_hub import snapshot_download

    try:
        t0 = time.perf_counter()
        path = snapshot_download(
            model_name,
            resume_download=True,
            local_files_only=False,
        )
        elapsed = time.perf_counter() - t0
        cached, detail = check_cached(model_name)
        print(f"  ✓ {model_name} — {detail} in {elapsed:.0f}s")
        return True
    except Exception as e:
        print(f"  ✗ {model_name} — download failed: {e}")
        return False


def show_status():
    print(f"Cache dir: {CACHE_DIR}\n")
    all_ok = True
    for model_name in [STAGE1_MODEL, STAGE2_MODEL]:
        cached, detail = check_cached(model_name)
        icon = "✓" if cached else "✗"
        desc = MODEL_DESCRIPTIONS.get(model_name, "")
        print(f"  {icon} {model_name}")
        print(f"      {desc}")
        print(f"      {detail}")
        if not cached:
            all_ok = False
        print()
    return all_ok


def main():
    parser = argparse.ArgumentParser(description="TIN Model Download Agent")
    parser.add_argument("--reranker", action="store_true", help="Download reranker model only")
    parser.add_argument("--embedder", action="store_true", help="Download embedder model only")
    parser.add_argument("--status", action="store_true", help="Check cache status and exit")
    args = parser.parse_args()

    if args.status:
        ok = show_status()
        sys.exit(0 if ok else 1)

    models = []
    if args.reranker:
        models = [STAGE2_MODEL]
    elif args.embedder:
        models = [STAGE1_MODEL]
    else:
        models = [STAGE1_MODEL, STAGE2_MODEL]

    print("=" * 55)
    print("  TIN — Model Download Agent")
    print("=" * 55)

    if args.reranker or args.embedder:
        print(f"\nDownloading {len(models)} model(s)...")
    else:
        print(f"\nDownloading both models ({len(models)})...")

    success = True
    for model_name in models:
        if not download_model(model_name):
            success = False

    print()
    print("─" * 55)
    if success:
        print("  All models downloaded successfully ✓")
        print("  Run pipeline: python main.py --generate-sample && python main.py")
    else:
        print("  Some downloads failed — check network and retry")
        sys.exit(1)


if __name__ == "__main__":
    main()
