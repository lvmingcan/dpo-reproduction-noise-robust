"""Sample completions from the SFT model and construct preference pairs.

For each prompt we sample 4 completions and score them with a pre-trained
sentiment classifier (positive probability).  All C(4,2)=6 pairs are emitted,
so each prompt contributes 6 preference pairs, following the DPO paper's
controlled sentiment setup (where the paper samples 4 completions and makes 6
pairs for 25,000 prefixes; we scale this down).
"""
from __future__ import annotations

import argparse
import itertools
import os
import time
from pathlib import Path

from dpo_core import (
    DATA_DIR,
    RESULTS_DIR,
    classifier_positive_probabilities,
    generate_completions,
    pick_device,
    read_jsonl,
    seed_everything,
    write_json,
    write_jsonl,
)

os.environ.setdefault("HF_HOME", str(DATA_DIR.parent / ".hf_cache"))

import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-model", default=str(DATA_DIR.parent / "models" / "sft"))
    parser.add_argument("--classifier", default="distilbert-base-uncased-finetuned-sst-2-english")
    parser.add_argument("--prefix-file", default=str(DATA_DIR / "pref_source.jsonl"))
    parser.add_argument("--num-prompts", type=int, default=1000)
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--generation-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-prefix", default="sentiment")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = pick_device()
    print(f"device={device}")

    tokenizer = AutoTokenizer.from_pretrained(args.sft_model)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.sft_model).to(device)
    model.eval()

    classifier_tokenizer = AutoTokenizer.from_pretrained(args.classifier)
    classifier = AutoModelForSequenceClassification.from_pretrained(args.classifier).to(device)
    classifier.eval()

    rows = read_jsonl(Path(args.prefix_file))[: args.num_prompts]
    prompts = [row["prefix"] for row in rows]
    started = time.time()
    generated = generate_completions(
        model,
        tokenizer,
        prompts,
        num_return_sequences=args.num_candidates,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        batch_size=args.generation_batch_size,
        seed=args.seed,
        device=device,
    )
    # generate_completions iterates over prompts in order and emits exactly
    # num_return_sequences rows per prompt, so candidate i maps to prompt
    # i // num_candidates.
    texts = [row["text"] for row in generated]
    scores = classifier_positive_probabilities(
        classifier_tokenizer, classifier, texts, batch_size=64, device=device
    )
    for row, score in zip(generated, scores):
        row["reward"] = float(score)

    candidates = []
    for prompt_index in range(len(prompts)):
        block = generated[prompt_index * args.num_candidates : (prompt_index + 1) * args.num_candidates]
        candidates.append(
            {
                "prompt_index": prompt_index,
                "prompt": prompts[prompt_index],
                "prompt_ids": block[0]["prompt_ids"],
                "candidates": [
                    {
                        "completion_ids": row["completion_ids"],
                        "text": row["text"],
                        "completion": row["completion"],
                        "reward": row["reward"],
                    }
                    for row in block
                ],
            }
        )
    write_jsonl(DATA_DIR / f"{args.output_prefix}_candidates.jsonl", candidates)

    pairs = []
    tied_pairs_excluded = 0
    for entry in candidates:
        ranked = sorted(entry["candidates"], key=lambda item: item["reward"])
        for low, high in itertools.combinations(ranked, 2):
            if high["reward"] <= low["reward"]:
                tied_pairs_excluded += 1
                continue
            pairs.append(
                {
                    "pair_index": len(pairs),
                    "prompt_index": entry["prompt_index"],
                    "prompt": entry["prompt"],
                    "prompt_ids": entry["prompt_ids"],
                    "chosen_ids": high["completion_ids"],
                    "rejected_ids": low["completion_ids"],
                    "chosen_text": high["text"],
                    "rejected_text": low["text"],
                    "chosen_completion": high["completion"],
                    "rejected_completion": low["completion"],
                    "chosen_reward": high["reward"],
                    "rejected_reward": low["reward"],
                    "reward_margin": high["reward"] - low["reward"],
                }
            )
    write_jsonl(DATA_DIR / f"{args.output_prefix}_pairs.jsonl", pairs)
    write_json(
        RESULTS_DIR / f"{args.output_prefix}_sampling_metadata.json",
        {
            "args": vars(args),
            "device": str(device),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "num_prompts": len(candidates),
            "num_candidates_per_prompt": args.num_candidates,
            "num_pairs": len(pairs),
            "num_tied_pairs_excluded": tied_pairs_excluded,
            "seconds": time.time() - started,
            "mean_reward_all_candidates": sum(scores) / max(1, len(scores)),
            "mean_reward_margin": sum(p["reward_margin"] for p in pairs) / max(1, len(pairs)),
        },
    )
    print(f"Wrote {len(candidates)} prompt blocks, {len(pairs)} preference pairs; {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
