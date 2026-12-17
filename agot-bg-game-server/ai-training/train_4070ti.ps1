param(
    [int]$Players = 3,
    [int]$TotalSteps = 12000000,
    [string]$SaveDir = "",
    [string]$Resume = "",
    [string]$InitWeights = ""
)

$ErrorActionPreference = "Stop"

$PythonExe = "D:\miniconda3\envs\agot-rl\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "CUDA Python env not found at $PythonExe. Run .\ai-training\setup_cuda_env.ps1 first."
}

$ServerDir = Split-Path -Parent $PSScriptRoot
$TrainScript = Join-Path $PSScriptRoot "python\ppo_train.py"

if ($SaveDir -eq "") {
    $SaveDir = "ai-training/checkpoints/${Players}p_4070ti_run"
}

$TrainArgs = @(
    $TrainScript,
    "--players", "$Players",
    "--workers", "16",
    "--envs-per-worker", "8",
    "--d-model", "192",
    "--n-heads", "6",
    "--n-layers", "4",
    "--total-steps", "$TotalSteps",
    "--rollout-steps", "256",
    "--minibatch-size", "1024",
    "--update-epochs", "4",
    "--gamma", "0.998",
    "--gae-lambda", "0.95",
    "--lr", "1.5e-4",
    "--lr-schedule", "cosine",
    "--ent-coef", "0.012",
    "--target-kl", "0.025",
    "--self-play-frac", "0.55",
    "--random-opp-frac", "0.10",
    "--snapshot-interval", "15",
    "--snapshot-pool-size", "24",
    "--eval-interval", "20",
    "--eval-games", "45",
    "--eval-heuristic",
    "--eval-deterministic",
    "--save-interval", "25",
    "--amp",
    "--device", "cuda",
    "--save-dir", $SaveDir
)

if ($Resume -ne "") {
    $TrainArgs += @("--resume", $Resume)
} elseif ($InitWeights -ne "") {
    $TrainArgs += @("--init-weights", $InitWeights)
}

Write-Host "[AGoT Train] Server Dir : $ServerDir"
Write-Host "[AGoT Train] Python     : $PythonExe"
Write-Host "[AGoT Train] Command    : $PythonExe $($TrainArgs -join ' ')"

Push-Location $ServerDir
try {
    & $PythonExe @TrainArgs
    $exitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}

if ($exitCode -ne 0) {
    exit $exitCode
}
