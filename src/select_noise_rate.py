"""Select the assumed noise rate using the clean validation preference accuracy.

This implements the validation-calibrated NA-DPO (VC-NA-DPO) protocol described
in the report.  It only reads results produced by the noise experiment.
"""
from __future__ import annotations

import json
from pathlib import Path

from dpo_core import RESULTS_DIR, write_json


def final_validation(tag: str) -> tuple[float, float, float | None, float | None]:
    path = RESULTS_DIR / f"{tag}_log.json"
    obj = json.loads(path.read_text(encoding="utf-8"))
    last = obj["log"][-1]
    eval_path = RESULTS_DIR / f"{tag}_eval.json"
    reward = kl = None
    if eval_path.exists():
        m = json.loads(eval_path.read_text(encoding="utf-8"))["metrics"]
        reward, kl = m["reward"], m["kl"]
    return float(last["val_accuracy"]), float(last["val_loss"]), reward, kl


def main() -> None:
    # The true injected noise rate for this calibration experiment is 0.2.
    candidates = [
        {"assumed_eta": 0.0, "method": "DPO", "tag": "noise_dpo_eta020"},
        {"assumed_eta": 0.1, "method": "NA-DPO", "tag": "calib_true020_hat010"},
        {"assumed_eta": 0.2, "method": "NA-DPO", "tag": "noise_na_eta020"},
    ]
    rows = []
    for candidate in candidates:
        val_acc, val_loss, reward, kl = final_validation(candidate["tag"])
        rows.append({**candidate, "val_accuracy": val_acc, "val_loss": val_loss, "reward": reward, "kl": kl})
    # Pre-specified selection rule: highest final clean-validation pair accuracy.
    # Ties are broken toward the smaller assumed eta (the simpler/less aggressive
    # noise correction), transparently recorded in the output.
    rows.sort(key=lambda row: (-row["val_accuracy"], row["assumed_eta"]))
    selected = rows[0]
    output = {
        "true_eta": 0.2,
        "selection_rule": "max final clean-validation pair accuracy; ties -> smaller assumed eta",
        "candidates": rows,
        "selected": selected,
    }
    write_json(RESULTS_DIR / "noise_calibration.json", output)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
