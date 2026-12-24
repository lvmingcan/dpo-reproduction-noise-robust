param(
    [string]$Python = ""
)

$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"

# Prefer a normal in-project venv (as documented in README).  The authors also
# ran from a shared workspace-level venv; accept that as a fallback.
if (-not $Python) {
    foreach ($candidate in @(".venv\Scripts\python.exe", "..\.venv-dpo\Scripts\python.exe")) {
        if (Test-Path $candidate) { $Python = $candidate; break }
    }
}
if (-not $Python -or -not (Test-Path $Python)) {
    throw "No Python environment found. Create .venv inside ml_final (see README)."
}
Write-Host "Using Python: $Python"

# Paper default settings for the scaled reproduction:
# 900 preference prompts train / 100 clean validation prompts, 2 epochs,
# AdamW 1e-5, batch 16.  Betas follow the paper's grid plus 0.5 for a
# better-resolved frontier at this smaller scale.
$betas = @(
    @{ beta = 0.05; tag = "dpo_b005" },
    @{ beta = 0.1;  tag = "dpo_b01"  },
    @{ beta = 0.5;  tag = "dpo_b05"  },
    @{ beta = 1.0;  tag = "dpo_b1"   },
    @{ beta = 5.0;  tag = "dpo_b5"   }
)

foreach ($item in $betas) {
    $tag = $item.tag
    $beta = $item.beta
    Write-Host "=== Training $tag (beta=$beta) ==="
    & $Python "src\train_dpo.py" `
        --pairs-file "data\sentiment_pairs.jsonl" `
        --beta $beta `
        --epochs 2 `
        --lr 1e-5 `
        --batch-size 16 `
        --seed 42 `
        --eval-every 100 `
        --output-dir "models\$tag" `
        --tag $tag 2>&1 | Tee-Object -FilePath "results\${tag}.log"

    Write-Host "=== Evaluating $tag ==="
    & $Python "src\evaluate_model.py" `
        --policy-dir "models\$tag" `
        --ref-dir "models\sft" `
        --prompt-end 100 `
        --num-samples 4 `
        --seed 42 `
        --tag $tag 2>&1 | Tee-Object -FilePath "results\${tag}_eval.log"
}

Write-Host "=== Preferred-FT baseline ==="
& $Python "src\train_preferred_ft.py" `
    --epochs 2 `
    --lr 1e-5 `
    --batch-size 16 `
    --output-dir "models\preferred_ft" `
    --tag "preferred_ft" 2>&1 | Tee-Object -FilePath "results\preferred_ft.log"

& $Python "src\evaluate_model.py" `
    --policy-dir "models\preferred_ft" `
    --ref-dir "models\sft" `
    --prompt-end 100 `
    --num-samples 4 `
    --seed 42 `
    --tag "preferred_ft" 2>&1 | Tee-Object -FilePath "results\preferred_ft_eval.log"

Write-Host "=== Building manifests, tables and figures ==="
& $Python "scripts\make_manifests.py"
& $Python "src\summarize_results.py"

Write-Host "=== Done ==="
