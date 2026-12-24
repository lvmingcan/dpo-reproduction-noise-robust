"""Create the run manifests consumed by summarize_results.py."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> None:
    main_runs = [
        {"label": "SFT", "tag": "sft", "kind": "sft"},
        {"label": "DPO β=0.05", "tag": "dpo_b005", "kind": "dpo", "beta": 0.05},
        {"label": "DPO β=0.1", "tag": "dpo_b01", "kind": "dpo", "beta": 0.1},
        {"label": "DPO β=0.5", "tag": "dpo_b05", "kind": "dpo", "beta": 0.5},
        {"label": "DPO β=1.0", "tag": "dpo_b1", "kind": "dpo", "beta": 1.0},
        {"label": "DPO β=5.0", "tag": "dpo_b5", "kind": "dpo", "beta": 5.0},
        {"label": "Preferred-FT", "tag": "preferred_ft", "kind": "preferred_ft"},
    ]
    for run in main_runs:
        path = RESULTS / f"{run['tag']}_eval.json"
        if not path.exists():
            raise SystemExit(f"missing evaluation: {path}")
    (RESULTS / "run_manifest.json").write_text(
        json.dumps(
            {"main": main_runs, "curves": [{"label": "dpo_b01", "log_tag": "dpo_b01"}]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    noise_runs = [
        {"label": "DPO, η=0 (clean)", "tag": "dpo_b01", "method": "dpo", "noise_rate": 0.0},
        {"label": "NA-DPO, η=0", "tag": "noise_na_eta000", "method": "na_dpo", "noise_rate": 0.0},
    ]
    for rate in (0.1, 0.2, 0.3):
        tag_rate = f"{int(round(rate * 100)):03d}"
        for method, prefix in (("dpo", "noise_dpo"), ("na_dpo", "noise_na")):
            tag = f"{prefix}_eta{tag_rate}"
            if (RESULTS / f"{tag}_eval.json").exists():
                noise_runs.append(
                    {
                        "label": f"{'DPO' if method == 'dpo' else 'NA-DPO'}, η={rate:g}",
                        "tag": tag,
                        "method": method,
                        "noise_rate": rate,
                    }
                )
    if (RESULTS / "noise_ls_eta020_eval.json").exists():
        noise_runs.append(
            {
                "label": "Label smoothing, η=0.2",
                "tag": "noise_ls_eta020",
                "method": "label_smoothing",
                "noise_rate": 0.2,
            }
        )
    noise_present = all(
        (RESULTS / f"{tag}_eval.json").exists()
        for tag in ["noise_na_eta000", "noise_dpo_eta010", "noise_na_eta010", "noise_dpo_eta020", "noise_na_eta020", "noise_dpo_eta030", "noise_na_eta030"]
    )
    if noise_present:
        (RESULTS / "noise_manifest.json").write_text(
            json.dumps({"runs": noise_runs, "curves": []}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print("wrote noise_manifest.json with", len(noise_runs), "runs")
    else:
        print("noise evaluations incomplete; wrote run_manifest.json only")
    print("wrote run_manifest.json")


if __name__ == "__main__":
    main()
