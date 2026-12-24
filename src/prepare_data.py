"""Prepare deterministic IMDB splits used by the reproduction.

Splits (train/test are disjoint):
  * SFT data: 8,000 labelled train reviews (both sentiments), one epoch.
  * Preference prompts: 1,000 held-out train reviews, 2-8 token prefixes.
  * Evaluation prompts: 200 test reviews, 2-8 token prefixes.

Only review text is used for language modelling; labels are kept only for
diagnostics and are never fed to the policy.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from dpo_core import DATA_DIR, seed_everything, write_json, write_jsonl

os.environ.setdefault("HF_HOME", str(DATA_DIR.parent / ".hf_cache"))

import numpy as np
import pandas as pd


def make_prefix(tokenizer, text: str, rng: np.random.Generator, min_len: int = 2, max_len: int = 8) -> str:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) < min_len:
        return ""
    k = int(rng.integers(min_len, max_len + 1))
    k = min(k, len(ids))
    prefix_ids = ids[:k]
    prefix = tokenizer.decode(prefix_ids, skip_special_tokens=True)
    return prefix.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sft-size", type=int, default=8000)
    parser.add_argument("--pref-prompts", type=int, default=1000)
    parser.add_argument("--eval-prompts", type=int, default=200)
    parser.add_argument("--tokenizer", default="gpt2")
    args = parser.parse_args()

    seed_everything(args.seed)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    # The official IMDB parquet files are stored under data/imdb (downloaded by
    # scripts/download_models.ps1).  Using pandas directly avoids an optional
    # dependency on the datasets package for this small, fixed dataset.
    train = pd.read_parquet(DATA_DIR / "imdb" / "train.parquet")
    test = pd.read_parquet(DATA_DIR / "imdb" / "test.parquet")
    rng = np.random.default_rng(args.seed)

    permutation = rng.permutation(len(train))
    sft_indices = permutation[: args.sft_size]
    pref_indices = permutation[args.sft_size : args.sft_size + args.pref_prompts * 3]
    sft_rows = [
        {
            "text": str(train.iloc[int(i)]["text"]),
            "label": int(train.iloc[int(i)]["label"]),
            "source_index": int(i),
        }
        for i in sft_indices
    ]
    write_jsonl(DATA_DIR / "sft_train.jsonl", sft_rows)

    # Sample candidate reviews until we have enough non-empty prefixes.  Prefix
    # lengths are sampled uniformly from 2..8 GPT-2 tokens, as in the paper's
    # controlled sentiment setup.
    preference_rows = []
    prefix_rng = np.random.default_rng(args.seed + 1)
    for source_index in pref_indices:
        prefix = make_prefix(tokenizer, str(train.iloc[int(source_index)]["text"]), prefix_rng)
        if prefix:
            preference_rows.append(
                {
                    "text": str(train.iloc[int(source_index)]["text"]),
                    "label": int(train.iloc[int(source_index)]["label"]),
                    "source_index": int(source_index),
                    "prefix": prefix,
                }
            )
        if len(preference_rows) >= args.pref_prompts:
            break
    if len(preference_rows) < args.pref_prompts:
        raise RuntimeError(f"only {len(preference_rows)} prefixes available; lower --pref-prompts")

    eval_rows = []
    eval_rng = np.random.default_rng(args.seed + 2)
    for offset in range(len(test)):
        prefix = make_prefix(tokenizer, str(test.iloc[offset]["text"]), eval_rng)
        if prefix:
            eval_rows.append(
                {
                    "text": str(test.iloc[offset]["text"]),
                    "label": int(test.iloc[offset]["label"]),
                    "source_index": offset,
                    "prefix": prefix,
                }
            )
        if len(eval_rows) >= args.eval_prompts:
            break

    write_jsonl(DATA_DIR / "pref_source.jsonl", preference_rows)
    write_jsonl(DATA_DIR / "eval_prompts.jsonl", eval_rows)
    write_json(
        DATA_DIR / "split_metadata.json",
        {
            "dataset": "imdb",
            "seed": args.seed,
            "sft_size": len(sft_rows),
            "pref_prompts": len(preference_rows),
            "eval_prompts": len(eval_rows),
            "prefix_token_range": [2, 8],
            "train_total": len(train),
            "test_total": len(test),
            "note": "IMDB train/test splits are disjoint; SFT and preference prompts are disjoint samples of train.",
        },
    )
    print(f"SFT rows: {len(sft_rows)}")
    print(f"Preference prefixes: {len(preference_rows)}")
    print(f"Evaluation prompts: {len(eval_rows)}")


if __name__ == "__main__":
    main()
