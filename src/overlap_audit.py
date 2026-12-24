"""Audit prompt-string overlap while respecting source-review disjointness.

The source IMDb reviews are disjoint across SFT/preference/test, but the
2-8 token prefix strings are short and can coincide accidentally.  This script
quantifies that overlap and can compute evaluation metrics excluding a chosen
test prefix using the per-prompt arrays stored by evaluate_model.py.
"""
from __future__ import annotations

import json
from pathlib import Path

from dpo_core import DATA_DIR, RESULTS_DIR, read_jsonl, write_json


def main() -> None:
    sft = read_jsonl(DATA_DIR / "sft_train.jsonl")
    pref_rows = read_jsonl(DATA_DIR / "pref_source.jsonl")
    eval_rows = read_jsonl(DATA_DIR / "eval_prompts.jsonl")
    train = pref_rows[:900]
    val = pref_rows[900:1000]
    test = eval_rows[:100]

    train_prefixes = [row["prefix"] for row in train]
    val_prefixes = [row["prefix"] for row in val]
    test_prefixes = [row["prefix"] for row in test]
    report = {
        "source_review_sets": {
            "sft_size": len(sft),
            "pref_size": len(pref_rows),
            "eval_size": len(eval_rows),
            "sft_vs_pref_source_overlap": len(
                {r["source_index"] for r in sft} & {r["source_index"] for r in pref_rows}
            ),
            "pref_vs_eval_source_overlap": "not comparable: train and test split indices are independent",
        },
        "prefix_string_uniqueness": {
            "train_count": len(train_prefixes),
            "train_unique": len(set(train_prefixes)),
            "val_count": len(val_prefixes),
            "val_unique": len(set(val_prefixes)),
            "pref_count": len(pref_rows),
            "pref_unique": len(set(row["prefix"] for row in pref_rows)),
            "test100_count": len(test_prefixes),
            "test100_unique": len(set(test_prefixes)),
        },
        "prefix_string_overlap": {
            "train_val": sorted(set(train_prefixes) & set(val_prefixes)),
            "train_test100": sorted(set(train_prefixes) & set(test_prefixes)),
            "train_eval200": sorted(set(train_prefixes) & set(row["prefix"] for row in eval_rows)),
        },
        "note": "Source reviews are disjoint. Prefix strings are 2-8 tokens and can coincide across different source reviews.",
    }
    write_json(RESULTS_DIR / "prompt_overlap.json", report)

    # Sensitivity: recompute metrics for eval files that store per-prompt
    # arrays, excluding the test prefix string(s) also present in train.
    overlap_test = set(report["prefix_string_overlap"]["train_test100"])
    sensitivity = {}
    for path in sorted(RESULTS_DIR.glob("*_eval.json")):
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            prompts = obj.get("prompts")
            rewards = obj.get("per_prompt_rewards")
            kls = obj.get("per_prompt_kls")
            if not prompts or rewards is None or kls is None:
                continue
            keep = [i for i, p in enumerate(prompts) if p not in overlap_test]
            sensitivity[path.name] = {
                "num_prompts_all": len(prompts),
                "num_prompts_excluding_overlap": len(keep),
                "excluded_prefixes": sorted(overlap_test),
                "reward_all": sum(rewards) / len(rewards),
                "reward_excluding_overlap": sum(rewards[i] for i in keep) / len(keep),
                "kl_all": sum(kls) / len(kls),
                "kl_excluding_overlap": sum(kls[i] for i in keep) / len(keep),
            }
        except Exception as exc:
            print(f"warning: could not audit {path.name}: {exc}")
    report["sensitivity_excluding_train_test_prefix_overlap"] = sensitivity
    write_json(RESULTS_DIR / "prompt_overlap.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
