"""Download all external assets needed by the reproduction.

Assets:
  * IMDB train/test parquet files from stanfordnlp/imdb (pinned revision);
  * GPT-2 (124M) weights/tokenizer from openai-community/gpt2;
  * DistilBERT SST-2 sentiment classifier.

The script is idempotent: existing files are reused.  Huge downloads can be
slow on residential connections; the custom parallel downloader
(``download_parallel.py``) is available as a resumable fallback.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

IMDB_REVISION = "e6281661ce1c48d982bc483cf8a173c1bbeb5d31"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
DISTILBERT_REVISION = "714eb0fa89d2f80546fda750413ed43d93601a13"

MODEL_ALLOW_PATTERNS = {
    "gpt2": [
        "config.json",
        "generation_config.json",
        "merges.txt",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "special_tokens_map.json",
    ],
    "distilbert-base-uncased-finetuned-sst-2-english": [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "special_tokens_map.json",
    ],
}


def download_imdb(force: bool = False) -> None:
    import urllib.request

    target_dir = PROJECT_ROOT / "data" / "imdb"
    target_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        destination = target_dir / f"{split}.parquet"
        if destination.exists() and destination.stat().st_size > 1_000_000 and not force:
            print(f"[IMDB] exists: {destination}")
            continue
        url = (
            "https://huggingface.co/datasets/stanfordnlp/imdb/resolve/"
            f"{IMDB_REVISION}/plain_text/{split}-00000-of-00001.parquet"
        )
        started = time.time()
        urllib.request.urlretrieve(url, destination)
        print(f"[IMDB] {split}: {destination.stat().st_size / 1e6:.1f} MB in {time.time() - started:.1f}s")


def download_models(force: bool = False) -> None:
    from huggingface_hub import snapshot_download

    repos = {
        "gpt2": GPT2_REVISION,
        "distilbert-base-uncased-finetuned-sst-2-english": DISTILBERT_REVISION,
    }
    cache_dir = PROJECT_ROOT / ".hf_cache" / "hub"
    for repo, revision in repos.items():
        print(f"[HF] {repo} @ {revision}")
        attempt = 0
        while True:
            try:
                path = snapshot_download(
                    repo,
                    revision=revision,
                    cache_dir=str(cache_dir),
                    allow_patterns=MODEL_ALLOW_PATTERNS[repo],
                )
                print(f"[HF] ready: {path}")
                break
            except Exception as exc:  # resume is handled by HF on the next call
                attempt += 1
                if attempt >= 4:
                    raise
                print(f"[HF] download interrupted ({exc}); retrying {attempt}/3 in 15s")
                time.sleep(15)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-models", action="store_true")
    args = parser.parse_args()
    download_imdb(force=args.force)
    if not args.skip_models:
        download_models(force=args.force)


if __name__ == "__main__":
    main()
