"""Core utilities for the DPO reproduction project.

The module is intentionally small and transparent so that every equation in
the accompanying report maps to a few lines of code.  In particular:
  * sequence log-probabilities are *sums* over completion tokens, matching DPO's
    sequence-level objective rather than length-normalized token averages;
  * the DPO loss is the standard Bradley-Terry binary cross-entropy;
  * the noise-aware variant is selected explicitly with ``noise_rate``.
"""
from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MATH_SIZES", "1")
# The shared scientist environment happens to have TensorFlow installed.
# Transformers otherwise imports it eagerly, which is slow and irrelevant here.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch
import torch.nn.functional as F

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def human_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{seconds / 60:.1f}min"


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)


def sequence_logps_batch(
    model: torch.nn.Module,
    examples: Sequence[tuple[Sequence[int], Sequence[int]]],
    pad_token_id: int,
    device: torch.device,
    autocast_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (sum log p(completion | prompt), completion token count) per example.

    ``examples`` contains raw token-id sequences, not padded tensors.  The loss
    mask is set only for completion tokens, so the prompt contributes nothing
    to the returned value.  A completion EOS token, if present, is included.
    """
    if not examples:
        raise ValueError("examples must not be empty")
    lengths = [len(p) + len(c) for p, c in examples]
    max_len = max(lengths)
    batch_size = len(examples)

    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    labels = torch.full((batch_size, max_len), -100, dtype=torch.long, device=device)

    for row, (prompt_ids, completion_ids) in enumerate(examples):
        seq = list(prompt_ids) + list(completion_ids)
        if not completion_ids:
            raise ValueError("empty completion")
        input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[row, : len(seq)] = 1
        labels[row, len(prompt_ids) : len(seq)] = torch.tensor(
            list(completion_ids), dtype=torch.long, device=device
        )

    if autocast_dtype is not None:
        with torch.autocast(device_type=device.type, dtype=autocast_dtype):
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    else:
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits

    shifted_logits = logits[:, :-1, :].float()
    shifted_labels = labels[:, 1:]
    token_log_probs = F.log_softmax(shifted_logits, dim=-1).gather(
        -1, shifted_labels.clamp(min=0).unsqueeze(-1)
    ).squeeze(-1)
    mask = shifted_labels.ne(-100)
    sums = (token_log_probs * mask).sum(dim=-1)
    counts = mask.sum(dim=-1)
    return sums, counts


def dpo_components(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float,
) -> dict[str, torch.Tensor]:
    """Compute the DPO logit and implicit-reward differences (without loss)."""
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = beta * (pi_logratios - ref_logratios)
    reward_chosen = beta * (policy_chosen_logps - ref_chosen_logps)
    reward_rejected = beta * (policy_rejected_logps - ref_rejected_logps)
    return {
        "logits": logits,
        "pi_logratios": pi_logratios,
        "ref_logratios": ref_logratios,
        "reward_chosen": reward_chosen,
        "reward_rejected": reward_rejected,
    }


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float,
    noise_rate: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """DPO loss (noise_rate=0) or symmetric-label-noise-aware DPO loss.

    The standard loss is ``-log sigmoid(z)``.  For a symmetric label-flip rate
    ``eta`` we use the exact noisy-label likelihood

        P(noisy label = chosen | z) = eta + (1 - 2 eta) sigmoid(z),
        L = -log [eta + (1 - 2 eta) sigmoid(z)].

    At eta=0 this reduces exactly to DPO; at eta=0.5 the loss is constant
    (uninformative labels).  The gradient vanishes for confidently wrong pairs
    instead of growing linearly, which is the robustness mechanism studied in
    the supplementary experiment.
    """
    if not (0.0 <= noise_rate < 0.5):
        raise ValueError("noise_rate must be in [0, 0.5)")
    components = dpo_components(
        policy_chosen_logps,
        policy_rejected_logps,
        ref_chosen_logps,
        ref_rejected_logps,
        beta,
    )
    logits = components["logits"]
    if noise_rate == 0.0:
        losses = -F.logsigmoid(logits)
    else:
        probs = torch.sigmoid(logits)
        noisy_likelihood = noise_rate + (1.0 - 2.0 * noise_rate) * probs
        losses = -torch.log(noisy_likelihood.clamp_min(1e-12))
    return losses.mean(), components


@torch.no_grad()
def generate_completions(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    num_return_sequences: int = 1,
    max_new_tokens: int = 40,
    temperature: float = 1.0,
    top_p: float = 0.95,
    batch_size: int = 16,
    seed: int = 0,
    device: torch.device | None = None,
) -> list[dict[str, Any]]:
    """Sample completions with left-padded batching for a decoder-only LM."""
    device = device or next(model.parameters()).device
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_id = tokenizer.eos_token_id
    old_eval = model.training
    model.eval()
    seed_everything(seed)
    rows: list[dict[str, Any]] = []
    try:
        for start in range(0, len(prompts), batch_size):
            batch_prompts = list(prompts[start : start + batch_size])
            encoded = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=tokenizer.model_max_length if tokenizer.model_max_length < 10000 else 512,
                add_special_tokens=False,
            ).to(device)
            outputs = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                top_p=top_p,
                top_k=0,
                num_return_sequences=num_return_sequences,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_id,
                use_cache=True,
                renormalize_logits=True,
            )
            prompt_width = encoded["input_ids"].shape[1]
            generated = outputs[:, prompt_width:].detach().cpu().tolist()
            for row_idx, prompt in enumerate(batch_prompts):
                prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                for sample_idx in range(num_return_sequences):
                    completion_ids = generated[row_idx * num_return_sequences + sample_idx]
                    if eos_id in completion_ids:
                        completion_ids = completion_ids[: completion_ids.index(eos_id) + 1]
                    text = tokenizer.decode(prompt_ids + completion_ids, skip_special_tokens=True)
                    completion_text = tokenizer.decode(completion_ids, skip_special_tokens=True)
                    rows.append(
                        {
                            "prompt": prompt,
                            "prompt_ids": prompt_ids,
                            "completion_ids": completion_ids,
                            "text": text,
                            "completion": completion_text,
                        }
                    )
    finally:
        tokenizer.padding_side = old_padding_side
        model.train(old_eval)
    return rows


@torch.no_grad()
def classifier_positive_probabilities(
    tokenizer: Any,
    classifier: torch.nn.Module,
    texts: Sequence[str],
    *,
    batch_size: int = 32,
    device: torch.device | None = None,
) -> list[float]:
    """Return P(positive | text) from a binary sequence classifier."""
    device = device or next(classifier.parameters()).device
    id2label = getattr(classifier.config, "id2label", {}) or {}
    positive_index = None
    for idx, label in id2label.items():
        if "POS" in str(label).upper():
            positive_index = int(idx)
            break
    if positive_index is None:
        positive_index = 1
    classifier.eval()
    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    result: list[float] = []
    try:
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            encoded = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(device)
            logits = classifier(**encoded).logits.float()
            probs = F.softmax(logits, dim=-1)[:, positive_index]
            result.extend(probs.detach().cpu().tolist())
    finally:
        tokenizer.padding_side = old_padding_side
    return result


def distinct_ngrams(texts: Sequence[str], n: int = 1) -> float:
    """Corpus-level distinct-n (unique n-grams / total n-grams)."""
    grams: list[tuple[str, ...]] = []
    for text in texts:
        tokens = text.split()
        grams.extend(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))
    if not grams:
        return 0.0
    return len(set(grams)) / len(grams)


@torch.no_grad()
def evaluate_policy(
    policy: torch.nn.Module,
    ref: torch.nn.Module,
    tokenizer: Any,
    classifier_tokenizer: Any,
    classifier: torch.nn.Module,
    prompts: Sequence[str],
    *,
    beta: float,
    num_samples: int = 4,
    max_new_tokens: int = 40,
    temperature: float = 1.0,
    top_p: float = 0.95,
    batch_size: int = 8,
    logp_batch_size: int = 32,
    seed: int = 0,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Monte-Carlo sentiment reward and sequence-level KL for one policy.

    Rewards are the mean classifier positive probability over generated
    samples.  KL is estimated as mean log(pi_theta(y|x)/pi_ref(y|x)) for
    y ~ pi_theta, which is an unbiased Monte-Carlo estimate of the full
    sequence-level KL for each prompt.
    """
    device = device or next(policy.parameters()).device
    generated = generate_completions(
        policy,
        tokenizer,
        prompts,
        num_return_sequences=num_samples,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        batch_size=batch_size,
        seed=seed,
        device=device,
    )
    texts = [row["text"] for row in generated]
    # Diversity is computed on completions only; the prompt is shared across
    # samples and would artificially depress corpus-level distinct-n.
    completion_texts = [row["completion"] for row in generated]
    rewards = classifier_positive_probabilities(
        classifier_tokenizer, classifier, texts, batch_size=64, device=device
    )

    # Tokenize policy generations with their true token paths, not re-tokenized
    # strings, so log ratios exactly correspond to the sampled tokens.
    policy_logps: list[float] = []
    ref_logps: list[float] = []
    lengths: list[int] = []
    for start in range(0, len(generated), logp_batch_size):
        batch = generated[start : start + logp_batch_size]
        examples = [(row["prompt_ids"], row["completion_ids"]) for row in batch]
        pi_sum, counts = sequence_logps_batch(policy, examples, tokenizer.pad_token_id, device)
        ref_sum, _ = sequence_logps_batch(ref, examples, tokenizer.pad_token_id, device)
        policy_logps.extend(pi_sum.detach().cpu().tolist())
        ref_logps.extend(ref_sum.detach().cpu().tolist())
        lengths.extend(counts.detach().cpu().tolist())

    kl_values = [p - r for p, r in zip(policy_logps, ref_logps)]
    n_prompts = len(prompts)
    per_prompt_rewards = [
        float(np.mean(rewards[i * num_samples : (i + 1) * num_samples])) for i in range(n_prompts)
    ]
    per_prompt_kls = [
        float(np.mean(kl_values[i * num_samples : (i + 1) * num_samples])) for i in range(n_prompts)
    ]
    return {
        "reward": float(np.mean(per_prompt_rewards)),
        "reward_std": float(np.std(per_prompt_rewards)),
        "kl": float(np.mean(per_prompt_kls)),
        "kl_std": float(np.std(per_prompt_kls)),
        "length": float(np.mean(lengths)),
        "distinct1": distinct_ngrams(completion_texts, 1),
        "distinct2": distinct_ngrams(completion_texts, 2),
        "num_prompts": n_prompts,
        "num_samples": num_samples,
        "samples": generated,
        "texts": texts,
        "rewards": rewards,
        "per_prompt_rewards": per_prompt_rewards,
        "per_prompt_kls": per_prompt_kls,
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    import json

    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Any) -> None:
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)


def git_short_hash() -> str:
    import subprocess

    try:
        result = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.stdout.strip() or "not-a-git-repo"
    except Exception:
        return "not-a-git-repo"
