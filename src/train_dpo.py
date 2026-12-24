"""DPO / noise-aware DPO training on generated sentiment preferences."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

from dpo_core import (
    DATA_DIR,
    RESULTS_DIR,
    dpo_loss,
    pick_device,
    read_jsonl,
    seed_everything,
    sequence_logps_batch,
    write_json,
)

os.environ.setdefault("HF_HOME", str(DATA_DIR.parent / ".hf_cache"))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))


class PreferenceDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def collate_preferences(batch):
    return batch


def reference_cache_path(
    pairs_file: Path, prompt_min: int, prompt_max: int, max_pairs: int | None, reference
) -> Path | None:
    """Deterministic cache path for clean (unflipped) reference log-probs."""
    model_path = Path(getattr(reference, "name_or_path", ""))
    if model_path.exists():
        candidates = [model_path / "pytorch_model.bin", model_path / "model.safetensors"]
        stats = []
        for candidate in candidates:
            if candidate.exists():
                stats.append(f"{candidate.name}:{candidate.stat().st_size}:{int(candidate.stat().st_mtime)}")
        fingerprint = "|".join([model_path.name, *stats]) or str(model_path)
    else:
        fingerprint = str(getattr(reference, "name_or_path", "unknown"))
    key = hashlib.sha1(
        f"{pairs_file.resolve()}|{prompt_min}|{prompt_max}|{max_pairs}|{fingerprint}".encode("utf-8")
    ).hexdigest()[:16]
    cache_dir = RESULTS_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"ref_logps_{pairs_file.stem}_{prompt_min}_{prompt_max}_{key}.pt"


def prepare_pair_data(
    pairs_file: Path,
    prompt_min: int,
    prompt_max: int,
    tokenizer,
    ref_model,
    device,
    *,
    label_noise_rate: float = 0.0,
    label_noise_seed: int = 123,
    max_pairs: int | None = None,
    autocast_dtype: torch.dtype | None = None,
    use_cache: bool = True,
) -> list[dict]:
    """Load pairs, restrict to prompt ids in [min, max), optionally flip labels.

    The label-noise flips are generated only from (noise_rate, noise_seed) and
    the row order, so every training method sees exactly the same corrupted
    dataset for a fixed seed.  Reference log-probabilities are first computed
    (or loaded) for the *clean* labels, then swapped along with the labels,
    keeping the corruption a pure relabelling operation.  Caching also ensures
    that all methods compare against exactly the same reference values.
    """
    all_rows = read_jsonl(pairs_file)
    rows = [row for row in all_rows if prompt_min <= int(row["prompt_index"]) < prompt_max]
    if max_pairs is not None:
        rows = rows[:max_pairs]
    if not rows:
        raise ValueError("no pairs selected")

    cache_path = reference_cache_path(pairs_file, prompt_min, prompt_max, max_pairs, ref_model)
    refs_chosen: list[float] | None = None
    refs_rejected: list[float] | None = None
    if use_cache and cache_path is not None and cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if len(cached["chosen"]) == len(rows):
            refs_chosen = cached["chosen"].tolist()
            refs_rejected = cached["rejected"].tolist()
            print(f"Loaded reference log-probs from {cache_path.name} ({len(rows)} pairs)")
    if refs_chosen is None or refs_rejected is None:
        refs_chosen = []
        refs_rejected = []
        batch_size = 64
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            examples = []
            for row in batch:
                examples.append((row["prompt_ids"], row["chosen_ids"]))
                examples.append((row["prompt_ids"], row["rejected_ids"]))
            sums, _ = sequence_logps_batch(
                ref_model, examples, tokenizer.pad_token_id, device, autocast_dtype=autocast_dtype
            )
            sums = sums.detach().cpu().tolist()
            refs_chosen.extend(sums[0::2])
            refs_rejected.extend(sums[1::2])
        if use_cache and cache_path is not None:
            torch.save(
                {
                    "chosen": torch.tensor(refs_chosen, dtype=torch.float32),
                    "rejected": torch.tensor(refs_rejected, dtype=torch.float32),
                    "pairs_file": str(pairs_file),
                    "prompt_min": prompt_min,
                    "prompt_max": prompt_max,
                    "max_pairs": max_pairs,
                },
                cache_path,
            )
            print(f"Cached reference log-probs to {cache_path.name} ({len(rows)} pairs)")

    rng = np.random.default_rng(label_noise_seed)
    flip = rng.random(len(rows)) < label_noise_rate
    for row, ref_c, ref_r, do_flip in zip(rows, refs_chosen, refs_rejected, flip):
        if do_flip:
            row["chosen_ids"], row["rejected_ids"] = row["rejected_ids"], row["chosen_ids"]
            row["chosen_text"], row["rejected_text"] = row["rejected_text"], row["chosen_text"]
            row["chosen_reward"], row["rejected_reward"] = (
                row["rejected_reward"],
                row["chosen_reward"],
            )
            row["reward_margin"] = row["chosen_reward"] - row["rejected_reward"]
            ref_c, ref_r = ref_r, ref_c
        row["ref_chosen_logp"] = ref_c
        row["ref_rejected_logp"] = ref_r
        row["was_label_flipped"] = bool(do_flip)
    return rows


def policy_logps(model, batch, tokenizer, device, autocast_dtype):
    examples = []
    for row in batch:
        examples.append((row["prompt_ids"], row["chosen_ids"]))
        examples.append((row["prompt_ids"], row["rejected_ids"]))
    sums, counts = sequence_logps_batch(
        model, examples, tokenizer.pad_token_id, device, autocast_dtype=autocast_dtype
    )
    return sums[0::2], sums[1::2], counts


@torch.no_grad()
def evaluate_pair_split(model, rows, tokenizer, device, autocast_dtype, beta):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total = 0
    for start in range(0, len(rows), 32):
        batch = rows[start : start + 32]
        pi_c, pi_r, _ = policy_logps(model, batch, tokenizer, device, autocast_dtype)
        ref_c = torch.tensor([row["ref_chosen_logp"] for row in batch], device=device)
        ref_r = torch.tensor([row["ref_rejected_logp"] for row in batch], device=device)
        losses, components = dpo_loss(pi_c, pi_r, ref_c, ref_r, beta)
        total_loss += float(losses) * len(batch)
        total_acc += float((components["logits"] > 0).float().sum())
        total += len(batch)
    return {"loss": total_loss / total, "accuracy": total_acc / total}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sft-model", default=str(DATA_DIR.parent / "models" / "sft"))
    parser.add_argument("--pairs-file", default=str(DATA_DIR / "sentiment_pairs.jsonl"))
    parser.add_argument("--train-min-prompt", type=int, default=0)
    parser.add_argument("--train-max-prompt", type=int, default=900)
    parser.add_argument("--val-min-prompt", type=int, default=900)
    parser.add_argument("--val-max-prompt", type=int, default=1000)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--loss", choices=["dpo", "noiseaware", "label_smoothing"], default="dpo")
    parser.add_argument("--assumed-noise-rate", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--label-noise-rate", type=float, default=0.0)
    parser.add_argument("--label-noise-seed", type=int, default=123)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--optimizer", choices=["adamw", "rmsprop"], default="adamw")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = pick_device()
    autocast_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else (torch.float16 if device.type == "cuda" else None)
    )
    print(f"device={device} autocast={autocast_dtype} tag={args.tag}")

    tokenizer = AutoTokenizer.from_pretrained(args.sft_model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    reference = AutoModelForCausalLM.from_pretrained(args.sft_model).to(device)
    reference.eval()
    for parameter in reference.parameters():
        parameter.requires_grad_(False)
    policy = AutoModelForCausalLM.from_pretrained(args.sft_model).to(device)

    train_rows = prepare_pair_data(
        Path(args.pairs_file),
        args.train_min_prompt,
        args.train_max_prompt,
        tokenizer,
        reference,
        device,
        label_noise_rate=args.label_noise_rate,
        label_noise_seed=args.label_noise_seed,
        max_pairs=args.max_pairs,
        autocast_dtype=autocast_dtype,
    )
    val_rows = prepare_pair_data(
        Path(args.pairs_file),
        args.val_min_prompt,
        args.val_max_prompt,
        tokenizer,
        reference,
        device,
        label_noise_rate=0.0,
        label_noise_seed=args.label_noise_seed,
        autocast_dtype=autocast_dtype,
    )
    print(f"train pairs={len(train_rows)} val pairs={len(val_rows)} flipped={sum(r['was_label_flipped'] for r in train_rows)}")
    print(f"validation rows also receive noise flags but are not corrupted: "
          f"{sum(r['was_label_flipped'] for r in val_rows)}")

    loader = DataLoader(
        PreferenceDataset(train_rows),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_preferences,
        num_workers=0,
        drop_last=False,
    )
    total_steps = math.ceil(len(loader) * args.epochs)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            policy.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
        )
    else:
        optimizer = torch.optim.RMSprop(policy.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            float(step + 1) / warmup_steps
            if step < warmup_steps
            else max(
                0.1,
                0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps))),
            )
        ),
    )

    started = time.time()
    log_rows = []
    running_loss = 0.0
    running_acc = 0.0
    running_n = 0
    step = 0
    for epoch in range(math.ceil(args.epochs)):
        policy.train()
        for batch in loader:
            if step >= total_steps:
                break
            pi_c, pi_r, _ = policy_logps(policy, batch, tokenizer, device, autocast_dtype)
            ref_c = torch.tensor([row["ref_chosen_logp"] for row in batch], device=device)
            ref_r = torch.tensor([row["ref_rejected_logp"] for row in batch], device=device)
            if args.loss == "label_smoothing":
                beta_value = args.beta
                # Reuse dpo_components through a direct logit computation.
                from dpo_core import dpo_components

                components = dpo_components(pi_c, pi_r, ref_c, ref_r, beta_value)
                z = components["logits"]
                eps = args.label_smoothing
                loss = -(1.0 - eps) * torch.nn.functional.logsigmoid(z) - eps * torch.nn.functional.logsigmoid(-z)
                loss = loss.mean()
                components["logits"] = z
            else:
                loss, components = dpo_loss(
                    pi_c,
                    pi_r,
                    ref_c,
                    ref_r,
                    args.beta,
                    noise_rate=args.assumed_noise_rate if args.loss == "noiseaware" else 0.0,
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            step += 1
            running_loss += float(loss.detach().cpu())
            running_acc += float((components["logits"].detach() > 0).float().mean().cpu())
            running_n += 1
            if step % args.eval_every == 0 or step == total_steps:
                val_metrics = evaluate_pair_split(
                    policy, val_rows, tokenizer, device, autocast_dtype, args.beta
                )
                entry = {
                    "step": step,
                    "train_loss": running_loss / max(1, running_n),
                    "train_accuracy": running_acc / max(1, running_n),
                    "val_loss": val_metrics["loss"],
                    "val_accuracy": val_metrics["accuracy"],
                    "lr": scheduler.get_last_lr()[0],
                    "elapsed_sec": time.time() - started,
                }
                log_rows.append(entry)
                print(
                    f"step {step}/{total_steps} train_loss={entry['train_loss']:.4f} "
                    f"train_acc={entry['train_accuracy']:.3f} val_loss={entry['val_loss']:.4f} "
                    f"val_acc={entry['val_accuracy']:.3f} elapsed={entry['elapsed_sec']:.1f}s",
                    flush=True,
                )
                running_loss = 0.0
                running_acc = 0.0
                running_n = 0
        if step >= total_steps:
            break

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    write_json(
        RESULTS_DIR / f"{args.tag}_log.json",
        {
            "args": vars(args),
            "device": str(device),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "train_pairs": len(train_rows),
            "val_pairs": len(val_rows),
            "flipped_train_pairs": int(sum(r["was_label_flipped"] for r in train_rows)),
            "flipped_pair_indices": [
                int(r.get("pair_index", index))
                for index, r in enumerate(train_rows)
                if r["was_label_flipped"]
            ],
            "total_steps": total_steps,
            "seconds": time.time() - started,
            "log": log_rows,
        },
    )
    print(f"Saved DPO policy to {output_dir} in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
