"""Supervised fine-tuning of GPT-2 on the IMDB review subset."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

from dpo_core import (
    DATA_DIR,
    RESULTS_DIR,
    pick_device,
    read_jsonl,
    seed_everything,
    write_json,
)

os.environ.setdefault("HF_HOME", str(DATA_DIR.parent / ".hf_cache"))

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys

# Allow `python src/train_sft.py` as well as module execution.
sys.path.insert(0, str(Path(__file__).resolve().parent))


class LanguageModelDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.eos_id = tokenizer.eos_token_id

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        ids = self.tokenizer(
            self.rows[index]["text"], add_special_tokens=False, truncation=True, max_length=self.max_length
        )["input_ids"]
        if len(ids) < self.max_length:
            ids = ids + [self.eos_id]
        return torch.tensor(ids, dtype=torch.long)


def collate(batch, pad_id: int):
    max_len = max(len(x) for x in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, seq in enumerate(batch):
        input_ids[i, : len(seq)] = seq
        attention_mask[i, : len(seq)] = 1
        labels[i, : len(seq)] = seq
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=0, help="0 means no cap (full epochs)")
    parser.add_argument("--output-dir", default=str(DATA_DIR.parent / "models" / "sft"))
    parser.add_argument("--sft-file", default=str(DATA_DIR / "sft_train.jsonl"))
    parser.add_argument("--tag", default="sft")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = pick_device()
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else (
        torch.float16 if device.type == "cuda" else None
    )
    print(f"device={device} autocast_dtype={dtype}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device)
    model.config.use_cache = True

    rows = read_jsonl(Path(args.sft_file))
    dataset = LanguageModelDataset(rows, tokenizer, args.max_length)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
        drop_last=False,
    )
    total_steps = math.ceil(len(loader) * args.epochs)
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (
            float(step + 1) / warmup_steps
            if step < warmup_steps
            else max(0.1, 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps))))
        ),
    )

    log_rows = []
    started = time.time()
    running_loss = 0.0
    running_n = 0
    step = 0
    batches_per_epoch = len(loader)
    for epoch in range(math.ceil(args.epochs)):
        model.train()
        for batch in loader:
            if step >= total_steps:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            if dtype is not None:
                with torch.autocast(device_type=device.type, dtype=dtype):
                    outputs = model(**batch, use_cache=False)
                    loss = outputs.loss
            else:
                outputs = model(**batch, use_cache=False)
                loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            step += 1
            running_loss += float(loss.detach().cpu())
            running_n += 1
            if step % args.eval_every == 0 or step == total_steps:
                mean_loss = running_loss / max(1, running_n)
                entry = {
                    "step": step,
                    "loss": mean_loss,
                    "lr": scheduler.get_last_lr()[0],
                    "elapsed_sec": time.time() - started,
                    "tokens": step * args.batch_size * args.max_length,
                }
                log_rows.append(entry)
                print(
                    f"step {step}/{total_steps} loss={mean_loss:.4f} "
                    f"lr={entry['lr']:.3e} elapsed={entry['elapsed_sec']:.1f}s",
                    flush=True,
                )
                running_loss = 0.0
                running_n = 0
        if step >= total_steps:
            break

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
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "total_steps": total_steps,
            "seconds": time.time() - started,
            "log": log_rows,
        },
    )
    print(f"Saved SFT model to {output_dir} in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
