"""Build tables and figures from result JSON files using run_manifest.json."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dpo_core import RESULTS_DIR, FIGURES_DIR, write_json

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 160,
        "savefig.bbox": "tight",
    }
)

COLORS = {
    "dpo": "#1f77b4",
    "sft": "#7f7f7f",
    "preferred_ft": "#2ca02c",
    "na_dpo": "#d62728",
    "label_smoothing": "#9467bd",
}


def load_eval(tag: str) -> dict:
    path = RESULTS_DIR / f"{tag}_eval.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def metrics_row(label: str, tag: str, beta=None, kind=None) -> dict:
    obj = load_eval(tag)
    m = obj["metrics"]
    return {
        "label": label,
        "tag": tag,
        "kind": kind,
        "beta": beta,
        "reward": m["reward"],
        "reward_std": m["reward_std"],
        "reward_se": m["reward_std"] / math.sqrt(m["num_prompts"]),
        "kl": m["kl"],
        "kl_std": m["kl_std"],
        "kl_se": m["kl_std"] / math.sqrt(m["num_prompts"]),
        "length": m["length"],
        "distinct1": m["distinct1"],
        "distinct2": m["distinct2"],
        "num_prompts": m["num_prompts"],
        "num_samples": m["num_samples"],
        "samples": obj.get("samples", []),
        "raw": obj,
    }


def plot_frontier(rows: list[dict], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    dpo_rows = [r for r in rows if r["kind"] == "dpo"]
    dpo_rows = sorted(dpo_rows, key=lambda r: (r["beta"] is None, r["beta"]))
    if dpo_rows:
        ax.plot(
            [r["kl"] for r in dpo_rows],
            [r["reward"] for r in dpo_rows],
            linestyle="--",
            linewidth=1.0,
            color=COLORS["dpo"],
            alpha=0.45,
            zorder=1,
        )
        ax.scatter(
            [r["kl"] for r in dpo_rows],
            [r["reward"] for r in dpo_rows],
            color=COLORS["dpo"],
            s=50,
            label="DPO",
            zorder=3,
        )
        for r in dpo_rows:
            ax.errorbar(
                [r["kl"]],
                [r["reward"]],
                xerr=[1.96 * r["kl_se"]],
                yerr=[1.96 * r["reward_se"]],
                fmt="none",
                ecolor=COLORS["dpo"],
                alpha=0.35,
                capsize=2,
                zorder=2,
            )
        offsets = {5.0: (6, -14), 1.0: (6, 7)}
        for r in dpo_rows:
            ax.annotate(
                f"β={r['beta']:g}",
                (r["kl"], r["reward"]),
                textcoords="offset points",
                xytext=offsets.get(r["beta"], (5, 5)),
                fontsize=8,
                color=COLORS["dpo"],
            )
    for kind, label, marker in [
        ("sft", "SFT", "s"),
        ("preferred_ft", "Preferred-FT", "^"),
    ]:
        for r in rows:
            if r["kind"] == kind:
                ax.scatter(
                    [r["kl"]],
                    [r["reward"]],
                    marker=marker,
                    s=65,
                    label=label,
                    color=COLORS.get(kind, "black"),
                    zorder=3,
                )
                ax.errorbar(
                    [r["kl"]],
                    [r["reward"]],
                    xerr=[1.96 * r["kl_se"]],
                    yerr=[1.96 * r["reward_se"]],
                    fmt="none",
                    ecolor="gray",
                    alpha=0.6,
                    capsize=2,
                    zorder=2,
                )
    ax.set_xlabel("Monte-Carlo sequence-level KL(πθ ‖ πref)")
    ax.set_ylabel("Expected sentiment reward (P(positive))")
    ax.set_title("IMDb sentiment control: reward–KL trade-off")
    ax.legend(frameon=False, fontsize=8, loc="best")
    ax.grid(alpha=0.2)
    fig.savefig(output)
    plt.close(fig)


def plot_noise(rows: list[dict], output: Path) -> None:
    if not rows:
        return
    methods = []
    for row in rows:
        if row["method"] not in methods:
            methods.append(row["method"])
    name_map = {
        "dpo": "DPO",
        "na_dpo": "NA-DPO (oracle η)",
        "label_smoothing": "Label-smoothed DPO",
        "na_dpo_selected": "NA-DPO (η selected)",
    }
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7))
    for method in methods:
        subset = sorted([r for r in rows if r["method"] == method], key=lambda r: r["noise_rate"])
        if not subset:
            continue
        color = COLORS.get(method.replace("_selected", ""), None)
        axes[0].errorbar(
            [r["noise_rate"] for r in subset],
            [r["reward"] for r in subset],
            yerr=[1.96 * r["reward_se"] for r in subset],
            marker="o",
            capsize=2,
            label=name_map.get(method, method),
            color=color,
        )
        axes[1].errorbar(
            [r["noise_rate"] for r in subset],
            [r["kl"] for r in subset],
            yerr=[1.96 * r["kl_se"] for r in subset],
            marker="o",
            capsize=2,
            label=name_map.get(method, method),
            color=color,
        )
    axes[0].set_xlabel("Injected symmetric label-flip rate η")
    axes[0].set_ylabel("Clean-test reward")
    axes[0].set_title("Reward under label noise")
    axes[1].set_xlabel("Injected symmetric label-flip rate η")
    axes[1].set_ylabel("KL to SFT reference")
    axes[1].set_title("KL under label noise")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def plot_gradient_weights(output: Path) -> None:
    """Analytical gradient weight dL/dz for DPO, NA-DPO, and label smoothing."""
    z = np.linspace(-8, 8, 500)
    sig = 1.0 / (1.0 + np.exp(-z))
    dpo = -sig  # d/dz [-log sigmoid(z)] = -(1 - sigmoid(z)) for loss? see note
    # d/dz [-log sigmoid(z)] = -(1 - sigmoid(z)); magnitude is 1-sig.
    dpo_mag = 1.0 - sig
    eta = 0.2
    p_noisy = eta + (1.0 - 2.0 * eta) * sig
    na_mag = np.abs((1.0 - 2.0 * eta) * sig * (1.0 - sig) / p_noisy)
    eps = 0.2
    ls_mag = np.abs((1.0 - eps) * (1 - sig) - eps * sig)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(z, dpo_mag, label="DPO: 1-σ(z)", color=COLORS["dpo"])
    ax.plot(z, na_mag, label="NA-DPO (η=0.2)", color=COLORS["na_dpo"])
    ax.plot(z, ls_mag, label="Label smoothing (ε=0.2)", color=COLORS["label_smoothing"])
    ax.set_xlabel("DPO logit z")
    ax.set_ylabel("|∂L/∂z|")
    ax.set_title("Gradient magnitude |∂L/∂z|")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)
    fig.savefig(output)
    plt.close(fig)


def plot_training_curves(tag: str, label: str, output: Path) -> None:
    path = RESULTS_DIR / f"{tag}_log.json"
    if not path.exists():
        return
    obj = json.loads(path.read_text(encoding="utf-8"))
    log = obj["log"]
    if not log:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    steps = [row["step"] for row in log]
    axes[0].plot(steps, [row["train_loss"] for row in log], label="train DPO loss")
    axes[0].plot(steps, [row["val_loss"] for row in log], label="clean-val DPO loss")
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("loss")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.2)
    axes[1].plot(steps, [row["train_accuracy"] for row in log], label="train pair accuracy")
    axes[1].plot(steps, [row["val_accuracy"] for row in log], label="clean-val accuracy")
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("accuracy")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.2)
    axes[0].set_title(f"{label}: loss")
    axes[1].set_title(f"{label}: preference accuracy")
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(RESULTS_DIR / "run_manifest.json"))
    parser.add_argument("--noise-manifest", default=str(RESULTS_DIR / "noise_manifest.json"))
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        raise SystemExit(f"missing manifest {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    for item in manifest["main"]:
        rows.append(metrics_row(item["label"], item["tag"], item.get("beta"), item["kind"]))
    table = pd.DataFrame(
        [{k: v for k, v in row.items() if k not in {"samples", "raw"}} for row in rows]
    )
    table.to_csv(RESULTS_DIR / "main_results.csv", index=False, float_format="%.6f")
    write_json(
        RESULTS_DIR / "main_results.json",
        [{k: v for k, v in row.items() if k != "raw"} for row in rows],
    )
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_frontier(rows, FIGURES_DIR / "reward_kl_frontier.png")
    plot_gradient_weights(FIGURES_DIR / "gradient_weights.png")
    for curve in manifest.get("curves", []):
        plot_training_curves(
            curve["log_tag"], curve["label"], FIGURES_DIR / f"training_curve_{curve['label']}.png"
        )

    noise_manifest_path = Path(args.noise_manifest)
    if noise_manifest_path.exists():
        noise_manifest = json.loads(noise_manifest_path.read_text(encoding="utf-8"))
        noise_rows = []
        for item in noise_manifest["runs"]:
            row = metrics_row(
                item["label"], item["tag"], item.get("beta"), item.get("kind", "noise")
            )
            row["method"] = item["method"]
            row["noise_rate"] = item["noise_rate"]
            noise_rows.append(row)
        noise_table = pd.DataFrame(
            [
                {
                    "label": row["label"],
                    "tag": row["tag"],
                    "method": row["method"],
                    "noise_rate": row["noise_rate"],
                    "reward": row["reward"],
                    "reward_se": row["reward_se"],
                    "kl": row["kl"],
                    "kl_se": row["kl_se"],
                    "length": row["length"],
                    "distinct1": row["distinct1"],
                    "distinct2": row["distinct2"],
                }
                for row in noise_rows
            ]
        )
        noise_table.to_csv(RESULTS_DIR / "noise_results.csv", index=False, float_format="%.6f")
        plot_noise(noise_rows, FIGURES_DIR / "noise_robustness.png")
        if noise_manifest.get("curves"):
            for curve in noise_manifest["curves"]:
                plot_training_curves(
                    curve["log_tag"], curve["label"], FIGURES_DIR / f"training_curve_{curve['label']}.png"
                )
        write_json(
            RESULTS_DIR / "noise_results.json",
            [{k: v for k, v in row.items() if k != "raw"} for row in noise_rows],
        )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
