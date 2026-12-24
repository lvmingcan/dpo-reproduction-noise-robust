"""Formula-level sanity tests for dpo_core (run: python tests/test_core.py)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F
from dpo_core import dpo_loss, sequence_logps_batch
from transformers import GPT2Config, GPT2LMHeadModel


def test_dpo_loss_values() -> None:
    def tensor(value):
        return torch.tensor([value], dtype=torch.float32)

    # policy = reference -> z=0 -> loss = log 2
    loss, comps = dpo_loss(tensor(-1.0), tensor(-1.0), tensor(-1.0), tensor(-1.0), 0.1)
    assert abs(float(loss) - math.log(2.0)) < 1e-6
    assert abs(float(comps["logits"]) - 0.0) < 1e-7

    # Pure DPO: choose policy logps so z = 2.
    # policy chosen - policy rejected = 20, reference difference = 0, beta=0.1.
    loss_dpo, comps = dpo_loss(tensor(0.0), tensor(-20.0), tensor(0.0), tensor(0.0), 0.1)
    assert abs(float(comps["logits"]) - 2.0) < 1e-6
    assert abs(float(loss_dpo) - (-F.logsigmoid(tensor(2.0)).item())) < 1e-6

    # Symmetric-noise loss at z=0 is -log(0.5) regardless of eta.
    for eta in (0.0, 0.1, 0.2, 0.3, 0.49):
        loss_na, _ = dpo_loss(tensor(0.0), tensor(0.0), tensor(0.0), tensor(0.0), 0.1, noise_rate=eta)
        assert abs(float(loss_na) - math.log(2.0)) < 1e-6

    # At large negative z, DPO loss is large, while NA loss approaches -log(eta).
    loss_dpo_neg, comps_neg = dpo_loss(tensor(-50.0), tensor(0.0), tensor(0.0), tensor(0.0), 1.0)
    loss_na_neg, comps_na_neg = dpo_loss(
        tensor(-50.0), tensor(0.0), tensor(0.0), tensor(0.0), 1.0, noise_rate=0.2
    )
    assert float(loss_dpo_neg) > 40.0
    assert abs(float(loss_na_neg) - (-math.log(0.2))) < 0.01
    assert float(comps_na_neg["logits"]) < -10.0
    assert float(comps_neg["logits"]) < -10.0


def test_sequence_logps_masking() -> None:
    torch.manual_seed(0)
    config = GPT2Config(
        n_layer=1, n_head=2, n_embd=16, n_positions=32, vocab_size=50, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0
    )
    model = GPT2LMHeadModel(config).eval()
    examples = [
        ([1, 2, 3], [4, 5]),
        ([1, 2], [6, 7, 8, 9]),
        ([1, 2, 3, 4], [10]),
    ]
    sums, counts = sequence_logps_batch(model, examples, pad_token_id=0, device=torch.device("cpu"))
    for i, (prompt_ids, completion_ids) in enumerate(examples):
        full = torch.tensor([prompt_ids + completion_ids])
        logits = model(full, use_cache=False).logits
        log_probs = F.log_softmax(logits[0, :-1].float(), dim=-1)
        manual = 0.0
        for pos in range(len(prompt_ids), len(prompt_ids) + len(completion_ids)):
            manual += float(log_probs[pos - 1, full[0, pos]])
        assert abs(float(sums[i]) - manual) < 1e-4, (sums[i], manual)
        assert int(counts[i]) == len(completion_ids)


if __name__ == "__main__":
    test_dpo_loss_values()
    test_sequence_logps_masking()
    print("All dpo_core formula tests passed")
