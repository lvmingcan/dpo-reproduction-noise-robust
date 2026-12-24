"""Cheap integrity checks for the artifacts backing the report."""
from __future__ import annotations

import json
import math
from pathlib import Path

from dpo_core import DATA_DIR, RESULTS_DIR, read_jsonl


def check(condition: bool, message: str, failures: list[str]) -> None:
    print(("PASS" if condition else "FAIL") + "  " + message)
    if not condition:
        failures.append(message)


def main() -> None:
    failures: list[str] = []

    pairs_path = DATA_DIR / "sentiment_pairs.jsonl"
    if pairs_path.exists():
        pairs = read_jsonl(pairs_path)
        check(len(pairs) > 0, f"preference pairs present ({len(pairs)})", failures)
        check(
            all(p["chosen_reward"] > p["rejected_reward"] for p in pairs),
            "every pair has chosen_reward > rejected_reward",
            failures,
        )
        check(
            all(int(p["prompt_index"]) < 1000 for p in pairs),
            "preference prompt indices within [0, 1000)",
            failures,
        )
        by_prompt: dict[int, int] = {}
        for p in pairs:
            by_prompt[int(p["prompt_index"])] = by_prompt.get(int(p["prompt_index"]), 0) + 1
        check(
            all(5 <= count <= 6 for count in by_prompt.values()),
            "each prompt contributes 5-6 pairs (ties are excluded)",
            failures,
        )
        check(
            sum(count == 5 for count in by_prompt.values()) == 1,
            "exactly one prompt has a tied pair excluded (5 instead of 6)",
            failures,
        )
        train_pairs = [p for p in pairs if int(p["prompt_index"]) < 900]
        val_pairs = [p for p in pairs if int(p["prompt_index"]) >= 900]
        check(len(train_pairs) == 5399, "5,399 training pairs", failures)
        check(len(val_pairs) == 600, "600 clean validation pairs", failures)
        check(
            len({p["prompt"] for p in pairs}) < 1000,
            "prefix strings can repeat across different source reviews (documented in prompt_overlap.json)",
            failures,
        )

    sft_rows = read_jsonl(DATA_DIR / "sft_train.jsonl")
    pref_rows = read_jsonl(DATA_DIR / "pref_source.jsonl")
    eval_rows = read_jsonl(DATA_DIR / "eval_prompts.jsonl")
    check(len(sft_rows) == 8000, "8,000 SFT reviews", failures)
    check(len(pref_rows) == 1000, "1,000 preference prompts", failures)
    check(len(eval_rows) == 200, "200 test-evaluation prompts", failures)
    sft_indices = {r["source_index"] for r in sft_rows}
    pref_indices = {r["source_index"] for r in pref_rows}
    check(not (sft_indices & pref_indices), "SFT and preference train reviews are disjoint", failures)
    train_prompt_indices = {r["source_index"] for r in pref_rows[:900]}
    val_prompt_indices = {r["source_index"] for r in pref_rows[900:]}
    check(
        not (train_prompt_indices & val_prompt_indices),
        "train and validation source reviews are disjoint",
        failures,
    )
    train_prefixes = {r["prefix"] for r in pref_rows[:900]}
    val_prefixes = {r["prefix"] for r in pref_rows[900:]}
    test_prefixes = {r["prefix"] for r in eval_rows[:100]}
    overlap_path = RESULTS_DIR / "prompt_overlap.json"
    if overlap_path.exists():
        overlap = json.loads(overlap_path.read_text(encoding="utf-8"))
        check(
            overlap["prefix_string_overlap"]["train_val"] == sorted(train_prefixes & val_prefixes),
            "recorded train/val prefix-string overlap matches audit",
            failures,
        )
        check(
            overlap["prefix_string_overlap"]["train_test100"] == sorted(train_prefixes & test_prefixes),
            "recorded train/test prefix-string overlap matches audit",
            failures,
        )
    else:
        failures.append("results/prompt_overlap.json missing")

    # SFT-as-policy sanity check.
    sft_eval = RESULTS_DIR / "sft_eval.json"
    if sft_eval.exists():
        obj = json.loads(sft_eval.read_text(encoding="utf-8"))
        m = obj["metrics"]
        check(abs(m["kl"]) < 1e-3, f"SFT self-KL ≈ 0 (got {m['kl']:.6f})", failures)
        check(math.isfinite(m["reward"]), "SFT reward finite", failures)

    manifest_path = RESULTS_DIR / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in manifest["main"]:
            path = RESULTS_DIR / f"{item['tag']}_eval.json"
            check(path.exists(), f"evaluation exists: {item['tag']}", failures)
            if path.exists():
                obj = json.loads(path.read_text(encoding="utf-8"))
                m = obj["metrics"]
                check(
                    all(math.isfinite(m[k]) for k in ("reward", "kl", "length", "distinct1", "distinct2")),
                    f"metrics finite: {item['tag']}",
                    failures,
                )
                check(m["num_prompts"] >= 50, f"enough prompts: {item['tag']}", failures)
    else:
        failures.append("results/run_manifest.json missing")

    noise_manifest = RESULTS_DIR / "noise_manifest.json"
    if noise_manifest.exists():
        manifest = json.loads(noise_manifest.read_text(encoding="utf-8"))
        for item in manifest["runs"]:
            path = RESULTS_DIR / f"{item['tag']}_eval.json"
            check(path.exists(), f"noise evaluation exists: {item['tag']}", failures)

    print()
    if failures:
        print(f"{len(failures)} check(s) failed")
        raise SystemExit(1)
    print("All checks passed")


if __name__ == "__main__":
    main()
