"""Evaluate a saved policy on held-out prompts: reward, KL, length, diversity."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from dpo_core import (
    DATA_DIR,
    RESULTS_DIR,
    evaluate_policy,
    pick_device,
    read_jsonl,
    seed_everything,
    write_json,
)

os.environ.setdefault("HF_HOME", str(DATA_DIR.parent / ".hf_cache"))

import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", required=True)
    parser.add_argument("--ref-dir", default=str(DATA_DIR.parent / "models" / "sft"))
    parser.add_argument("--classifier", default="distilbert-base-uncased-finetuned-sst-2-english")
    parser.add_argument("--prompt-file", default=str(DATA_DIR / "eval_prompts.jsonl"))
    parser.add_argument("--prompt-start", type=int, default=0)
    parser.add_argument("--prompt-end", type=int, default=100)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--generation-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--max-saved-samples", type=int, default=12)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = pick_device()
    print(f"device={device} policy={args.policy_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.policy_dir)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    policy = AutoModelForCausalLM.from_pretrained(args.policy_dir).to(device)
    reference = AutoModelForCausalLM.from_pretrained(args.ref_dir).to(device)
    classifier_tokenizer = AutoTokenizer.from_pretrained(args.classifier)
    classifier = AutoModelForSequenceClassification.from_pretrained(args.classifier).to(device)
    classifier.eval()
    reference.eval()
    policy.eval()

    rows = read_jsonl(Path(args.prompt_file))
    prompts = [row["prefix"] for row in rows[args.prompt_start : args.prompt_end]]
    started = time.time()
    metrics = evaluate_policy(
        policy,
        reference,
        tokenizer,
        classifier_tokenizer,
        classifier,
        prompts,
        beta=0.1,
        num_samples=args.num_samples,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        batch_size=args.generation_batch_size,
        seed=args.seed,
        device=device,
    )
    # Avoid storing every generated text in the per-run JSON; keep a small
    # reproducible sample plus the aggregate metrics.
    saved_samples = []
    for index in range(min(args.max_saved_samples, len(prompts))):
        block = metrics["samples"][index * args.num_samples : (index + 1) * args.num_samples]
        saved_samples.append(
            {
                "prompt": prompts[index],
                "completions": [
                    {
                        "text": row["text"],
                        "token_length": len(row["completion_ids"]),
                        "reward": metrics["rewards"][index * args.num_samples + offset],
                    }
                    for offset, row in enumerate(block)
                ],
            }
        )
    output = {
        "args": vars(args),
        "device": str(device),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "seconds": time.time() - started,
        "metrics": {
            "reward": metrics["reward"],
            "reward_std": metrics["reward_std"],
            "kl": metrics["kl"],
            "kl_std": metrics["kl_std"],
            "length": metrics["length"],
            "distinct1": metrics["distinct1"],
            "distinct2": metrics["distinct2"],
            "num_prompts": metrics["num_prompts"],
            "num_samples": metrics["num_samples"],
        },
        # Per-prompt arrays make it possible to audit/exclude a specific
        # prompt (e.g. a short prefix string that also occurs in train)
        # without re-running generation.
        "prompts": prompts,
        "per_prompt_rewards": metrics["per_prompt_rewards"],
        "per_prompt_kls": metrics["per_prompt_kls"],
        "samples": saved_samples,
    }
    write_json(RESULTS_DIR / f"{args.tag}_eval.json", output)
    print(json.dumps(output["metrics"], indent=2))


if __name__ == "__main__":
    main()
