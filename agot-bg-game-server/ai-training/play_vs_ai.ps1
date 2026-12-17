param(
    [string]$Checkpoint = "ai-training/checkpoints/3p_4070ti_v5/best.pt",
    [int]$Port = 5055,
    [string]$Device = "auto",
    [switch]$Deterministic,
    [double]$Temperature = 0.8,
    [int]$BotDelayMs = 300,
    [switch]$UseLookahead,
    [int]$TopK = 6,
    [int]$Horizon = 18,
    [int]$SimRollouts = 2,
    [double]$PiklTemp = 0.12,
    [switch]$NewGame,
    [switch]$NoClient
)

$ErrorActionPreference = "Stop"

$ServerDir = Split-Path -Parent $PSScriptRoot
$PythonExe = "D:\miniconda3\envs\agot-rl\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "Python env not found at $PythonExe. Run .\ai-training\setup_cuda_env.ps1 first."
}

function Resolve-CheckpointPath {
    param([string]$InputPath)

    $candidate = if ([System.IO.Path]::IsPathRooted($InputPath)) {
        $InputPath
    } else {
        Join-Path $ServerDir $InputPath
    }

    if (Test-Path $candidate) {
        return (Resolve-Path $candidate).Path
    }

    # Helpful fallback chain if default v5 checkpoint is missing
    if ($InputPath -eq "ai-training/checkpoints/3p_4070ti_v5/best.pt") {
        foreach ($fallbackRel in @(
            "ai-training/checkpoints/3p_4070ti_v5/champion.pt",
            "ai-training/checkpoints/3p_4070ti_v4/best.pt",
            "ai-training/checkpoints/3p_4070ti_v3/latest.pt",
            "ai-training/checkpoints/3p_4070ti_v5/latest.pt",
            "ai-training/checkpoints/3p_4070ti_v4/latest.pt",
            "ai-training/checkpoints/3p_4070ti_v3/best.pt",
            "ai-training/checkpoints/3p_4070ti_v2/latest.pt",
            "ai-training/checkpoints/3p_4070ti_v2/best.pt",
            "ai-training/checkpoints/3p_4070ti_v1/latest.pt"
        )) {
            $fb = Join-Path $ServerDir $fallbackRel
            if (Test-Path $fb) {
                Write-Warning "Default checkpoint '$candidate' not found; falling back to '$fb'."
                return (Resolve-Path $fb).Path
            }
        }
    }

    $dir = Split-Path -Parent $candidate
    $latestInSameDir = Join-Path $dir "latest.pt"
    if (Test-Path $latestInSameDir) {
        Write-Warning "Checkpoint '$candidate' not found; falling back to '$latestInSameDir'."
        return (Resolve-Path $latestInSameDir).Path
    }

    throw "Checkpoint not found: '$candidate' (and no 'latest.pt' fallback found in '$dir')."
}

$ResolvedCkpt = Resolve-CheckpointPath -InputPath $Checkpoint

$SavePath = Join-Path $ServerDir "src\server\website-client\local-entire-game.json"
if (Test-Path $SavePath) {
    if ($NewGame) {
        $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
        $BackupPath = Join-Path $ServerDir "src\server\website-client\local-entire-game.bak.$stamp.json"
        Move-Item -LiteralPath $SavePath -Destination $BackupPath
        Write-Host "[AGoT Play] Moved previous local save to $BackupPath (starting fresh 3P lobby)."
    } else {
        Write-Host "[AGoT Play] Existing save detected: $SavePath"
        Write-Host "            Server will resume it. Pass -NewGame to archive it and start a fresh 3P lobby."
    }
}

$InferenceScript = Join-Path $PSScriptRoot "python\inference_server.py"
$UseDet = $Deterministic -or $UseLookahead
$DetFlag = if ($UseDet) { " --deterministic" } else { "" }
$SearchMode = if ($UseLookahead) { "lookahead" } else { "raw" }
$InferenceUrl = "http://127.0.0.1:$Port"

$SafeServerDir = $ServerDir.Replace("'", "''")
$SafeCkpt = $ResolvedCkpt.Replace("'", "''")
$SafeInferScript = $InferenceScript.Replace("'", "''")

$LookaheadEnvVars = if ($UseLookahead) {
    "`$env:BOT_SEARCH_MODE='lookahead'; `$env:BOT_TOP_K='$TopK'; `$env:BOT_HORIZON='$Horizon'; `$env:BOT_SIM_ROLLOUTS='$SimRollouts'; `$env:BOT_PIKL_TEMP='$PiklTemp';"
} else {
    "`$env:BOT_SEARCH_MODE='raw';"
}

$CmdInference = "Set-Location -LiteralPath '$SafeServerDir'; Write-Host '=== RL Inference Server ($InferenceUrl) ===' -ForegroundColor Cyan; & '$PythonExe' '$SafeInferScript' --checkpoint '$SafeCkpt' --port $Port --device $Device --temperature $Temperature$DetFlag"
$CmdGameServer = "Set-Location -LiteralPath '$SafeServerDir'; Write-Host '=== Swords & Ravens Game Server (ws://127.0.0.1:5000) ===' -ForegroundColor Green; `$env:PLAYER_COUNT='3'; `$env:SEAT_NAMES='Human,RL_Lord_1,RL_Lord_2'; npm run run-server"
$CmdWsBot = "Set-Location -LiteralPath '$SafeServerDir'; Write-Host '=== RL WebSocket Bots (Seats 2 & 3) ===' -ForegroundColor Yellow; `$env:AI_USER_IDS='2,3'; `$env:GAME_WS_URL='ws://127.0.0.1:5000'; `$env:RL_INFERENCE_URL='$InferenceUrl'; `$env:BOT_DELAY_MS='$BotDelayMs'; $LookaheadEnvVars npx ts-node -T ai-training/rlWsBot.ts"
$CmdClient = "Set-Location -LiteralPath '$SafeServerDir'; Write-Host '=== Swords & Ravens Frontend (http://localhost:8080) ===' -ForegroundColor Magenta; npm run run-client"

$SearchModeDetail = if ($UseLookahead) { " (topK=$TopK, horizon=$Horizon, simRollouts=$SimRollouts, piklTemp=$PiklTemp)" } else { "" }

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Swords & Ravens: Human (Seat 1) vs 2x RL Bots (Seats 2,3)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Checkpoint : $ResolvedCkpt"
Write-Host "  Inference  : $InferenceUrl (device=$Device, det=$UseDet, temp=$Temperature)"
Write-Host "  SearchMode : $SearchMode$SearchModeDetail"
Write-Host "  Bot Delay  : ${BotDelayMs} ms"
Write-Host "  Game WS    : ws://127.0.0.1:5000 (PLAYER_COUNT=3, SEAT_NAMES=Human,RL_Lord_1,RL_Lord_2)"
Write-Host ""

Start-Process powershell -ArgumentList @("-NoExit", "-Command", $CmdInference) | Out-Null
Start-Sleep -Milliseconds 500
Start-Process powershell -ArgumentList @("-NoExit", "-Command", $CmdGameServer) | Out-Null
Start-Sleep -Milliseconds 500
Start-Process powershell -ArgumentList @("-NoExit", "-Command", $CmdWsBot) | Out-Null

if (-not $NoClient) {
    Start-Sleep -Milliseconds 500
    Start-Process powershell -ArgumentList @("-NoExit", "-Command", $CmdClient) | Out-Null
}

Write-Host "Launched all services in separate PowerShell windows." -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:"
Write-Host "  1. Wait ~10-15s for Webpack client + PyTorch inference server to finish starting."
Write-Host "  2. Open Chrome at:  http://localhost:8080/#/play/1" -ForegroundColor Yellow
Write-Host "  3. In the lobby, pick your House (Baratheon / Lannister / Stark)."
Write-Host "     RL_Lord_1 and RL_Lord_2 will automatically claim the other two Houses"
Write-Host "     and auto-confirm Ready Check when you start the game!"
Write-Host ""
