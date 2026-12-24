param(
    [string]$Python = ""
)

$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
if (-not $Python) {
    foreach ($candidate in @(".venv\Scripts\python.exe", "..\.venv-dpo\Scripts\python.exe")) {
        if (Test-Path $candidate) { $Python = $candidate; break }
    }
}
if (-not $Python -or -not (Test-Path $Python)) {
    throw "No Python environment found. Create .venv inside ml_final (see README)."
}
Write-Host "Using Python: $Python"

$noiseRates = @(0.1, 0.2, 0.3)

foreach ($eta in $noiseRates) {
    $etaTag = ("{0:000}" -f [int]($eta * 100))
    $dpoTag = "noise_dpo_eta$etaTag"
    $naTag  = "noise_na_eta$etaTag"

    Write-Host "=== $dpoTag (standard DPO, labels flipped at $eta) ==="
    & $Python "src\train_dpo.py" `
        --pairs-file "data\sentiment_pairs.jsonl" `
        --beta 0.1 --epochs 2 --lr 1e-5 --batch-size 16 --seed 42 `
        --label-noise-rate $eta --label-noise-seed 123 `
        --loss dpo --output-dir "models\$dpoTag" --tag $dpoTag 2>&1 |
        Tee-Object -FilePath "results\$dpoTag.log"
    & $Python "src\evaluate_model.py" --policy-dir "models\$dpoTag" --ref-dir "models\sft" `
        --prompt-end 100 --num-samples 4 --seed 42 --tag $dpoTag 2>&1 |
        Tee-Object -FilePath "results\${dpoTag}_eval.log"

    Write-Host "=== $naTag (NA-DPO, assumed eta=$eta) ==="
    & $Python "src\train_dpo.py" `
        --pairs-file "data\sentiment_pairs.jsonl" `
        --beta 0.1 --epochs 2 --lr 1e-5 --batch-size 16 --seed 42 `
        --label-noise-rate $eta --label-noise-seed 123 `
        --loss noiseaware --assumed-noise-rate $eta `
        --output-dir "models\$naTag" --tag $naTag 2>&1 |
        Tee-Object -FilePath "results\$naTag.log"
    & $Python "src\evaluate_model.py" --policy-dir "models\$naTag" --ref-dir "models\sft" `
        --prompt-end 100 --num-samples 4 --seed 42 --tag $naTag 2>&1 |
        Tee-Object -FilePath "results\${naTag}_eval.log"
}

Write-Host "=== Diagnostics: NA-DPO with eta=0 should equal DPO on clean data ==="
$naZeroTag = "noise_na_eta000"
& $Python "src\train_dpo.py" `
    --pairs-file "data\sentiment_pairs.jsonl" `
    --beta 0.1 --epochs 2 --lr 1e-5 --batch-size 16 --seed 42 `
    --label-noise-rate 0 --loss noiseaware --assumed-noise-rate 0 `
    --output-dir "models\$naZeroTag" --tag $naZeroTag 2>&1 |
    Tee-Object -FilePath "results\$naZeroTag.log"
& $Python "src\evaluate_model.py" --policy-dir "models\$naZeroTag" --ref-dir "models\sft" `
    --prompt-end 100 --num-samples 4 --seed 42 --tag $naZeroTag 2>&1 |
    Tee-Object -FilePath "results\${naZeroTag}_eval.log"

Write-Host "=== Calibration candidate: true noise eta=0.2, assumed eta hat=0.1 ==="
foreach ($hat in @(0.1)) {
    $hatTag = ("{0:000}" -f [int]($hat * 100))
    $calTag = "calib_true020_hat$hatTag"
    & $Python "src\train_dpo.py" `
        --pairs-file "data\sentiment_pairs.jsonl" `
        --beta 0.1 --epochs 2 --lr 1e-5 --batch-size 16 --seed 42 `
        --label-noise-rate 0.2 --label-noise-seed 123 `
        --loss noiseaware --assumed-noise-rate $hat `
        --output-dir "models\$calTag" --tag $calTag 2>&1 |
        Tee-Object -FilePath "results\$calTag.log"
    & $Python "src\evaluate_model.py" --policy-dir "models\$calTag" --ref-dir "models\sft" `
        --prompt-end 100 --num-samples 4 --seed 42 --tag $calTag 2>&1 |
        Tee-Object -FilePath "results\${calTag}_eval.log"
}

Write-Host "=== Selecting the assumed noise rate on clean validation ==="
& $Python "src\select_noise_rate.py"

Write-Host "=== Building noise manifest, tables and figure ==="
& $Python "scripts\make_manifests.py"
& $Python "src\summarize_results.py"

Write-Host "=== Done ==="
