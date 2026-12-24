"""Preferred-FT baseline: supervised fine-tuning on preferred completions.

The DPO paper uses this simple pseudo-supervised baseline (fine-tune the SFT
model on chosen completions y_w).  We mask the prompt tokens so the loss is
only on the completion, matching the interpretation "train on y_w given x".
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

from dpo_core import DATA_DIR, RESULTS_DIR, pick_device, read_jsonl, seed_everything, write_json

os.environ.setdefault("HF_HOME", str(DATA_DIR.parent / ".hf_cache"))

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


class PreferredDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        prompt_ids = row["prompt_ids"]
        completion_ids = row["chosen_ids"]
        seq = prompt_ids + completion_ids
        if len(seq) > self.max_length:
            # Keep the prompt but truncate the completion.
            completion_ids = completion_ids[: max(1, self.max_length - len(prompt_ids))]
            seq = prompt_ids + completion_ids
        labels = [-100] * len(prompt_ids) + completion_ids
        return torch.tensor(seq, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def collate(batch, pad_id: int):
    max_len = max(len(seq) for seq, _ in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, (seq, label) in enumerate(batch):
        input_ids[i, : len(seq)] = seq
        labels[i, : len(label)] = label
        attention_mask[i, : len(seq)] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sft-model", default=str(DATA_DIR.parent / "models" / "sft"))
    parser.add_argument("--pairs-file", default=str(DATA_DIR / "sentiment_pairs.jsonl"))
    parser.add_argument("--train-max-prompt", type=int, default=900)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = pick_device()
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else (torch.float16 if device.type == "cuda" else None)
    )
    print(f"device={device} autocast={dtype}")
    tokenizer = AutoTokenizer.from_pretrained(args.sft_model)
    tokenizer.pad_token = tokenizer.eos_token
    rows = [
        row
        for row in read_jsonl(Path(args.pairs_file))
        if int(row["prompt_index"]) < args.train_max_prompt
    ]
    dataset = PreferredDataset(rows, tokenizer, args.max_length)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    model = AutoModelForCausalLM.from_pretrained(args.sft_model).to(device)
    total_steps = math.ceil(len(loader) * args.epochs)
    warmup = max(1, int(0.05 * total_steps))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            float(step + 1) / warmup
            if step < warmup
            else max(0.1, 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup))))
        ),
    )
    started = time.time()
    step = 0
    running = 0.0
    n = 0
    for epoch in range(math.ceil(args.epochs)):
        model.train()
        for batch in loader:
            if step >= total_steps:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            if dtype is not None:
                with torch.autocast(device_type=device.type, dtype=dtype):
                    loss = model(**batch, use_cache=False).loss
            else:
                loss = model(**batch, use_cache=False).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            step += 1
            running += float(loss.detach().cpu())
            n += 1
        print(f"epoch {epoch + 1} steps {step}/{total_steps} loss {running / max(1, n):.4f}")
        running = 0.0
        n = 0
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    write_json(
        RESULTS_DIR / f"{args.tag}_train_log.json",
        {
            "args": vars(args),
            "device": str(device),
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "steps": total_steps,
            "seconds": time.time() - started,
        },
    )
    print(f"Saved Preferred-FT model to {output_dir} in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
