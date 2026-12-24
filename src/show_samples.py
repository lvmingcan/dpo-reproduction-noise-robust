"""Print a few generations for manual inspection (no metrics)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from dpo_core import DATA_DIR, pick_device, generate_completions, read_jsonl, seed_everything

os.environ.setdefault("HF_HOME", str(DATA_DIR.parent / ".hf_cache"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-file", default=str(DATA_DIR / "eval_prompts.jsonl"))
    parser.add_argument("--num-prompts", type=int, default=5)
    parser.add_argument("--num-samples", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    rows = read_jsonl(Path(args.prompt_file))[: args.num_prompts]
    generated = generate_completions(
        model,
        tokenizer,
        [r["prefix"] for r in rows],
        num_return_sequences=args.num_samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=0.95,
        batch_size=4,
        seed=args.seed,
        device=device,
    )
    for index, row in enumerate(rows):
        print("=" * 80)
        print("PROMPT:", row["prefix"])
        for j in range(args.num_samples):
            gen = generated[index * args.num_samples + j]
            print(f"--- sample {j + 1} ({len(gen['completion_ids'])} tokens) ---")
            print(gen["text"])


if __name__ == "__main__":
    main()
