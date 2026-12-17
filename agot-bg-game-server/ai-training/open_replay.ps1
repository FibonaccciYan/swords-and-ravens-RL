param(
    [int]$Port = 5080,
    [switch]$Background,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$ServerDir = Split-Path -Parent $PSScriptRoot
$ReplayScript = Join-Path $PSScriptRoot "replayServer.ts"
if (-not (Test-Path $ReplayScript)) {
    throw "Replay server script not found at $ReplayScript"
}

$BaseUrl = "http://127.0.0.1:$Port"
$HealthUrl = "$BaseUrl/api/matches"
$env:REPLAY_PORT = "$Port"

function Wait-ReplayReady {
    param([string]$Url, [int]$TimeoutSec = 30)
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        try {
            $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                return $true
            }
        } catch {
            Start-Sleep -Milliseconds 350
        }
    }
    return $false
}

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  AGoT Interactive Replay Studio ($BaseUrl)" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

if ($Background) {
    $SafeServerDir = $ServerDir.Replace("'", "''")
    $LaunchCmd = "Set-Location -LiteralPath '$SafeServerDir'; `$env:REPLAY_PORT='$Port'; npx ts-node -T ai-training/replayServer.ts"
    $proc = Start-Process powershell -ArgumentList @("-NoProfile", "-Command", $LaunchCmd) -PassThru -WindowStyle Minimized

    Write-Host "Waiting for Replay Studio server to listen on $BaseUrl ..."
    if (-not (Wait-ReplayReady -Url $HealthUrl -TimeoutSec 30)) {
        try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch {}
        throw "Replay Studio failed to become ready at $HealthUrl within 30 seconds."
    }

    Write-Host "Replay Studio is ready (PID=$($proc.Id)) -> $BaseUrl" -ForegroundColor Green
    if (-not $NoBrowser) {
        Start-Process $BaseUrl | Out-Null
    }
    return
}

# Foreground mode: spawn a lightweight background job to open the browser once ready
$openJob = $null
if (-not $NoBrowser) {
    $openJob = Start-Job -ScriptBlock {
        param($TargetHealthUrl, $TargetUrl)
        $deadline = (Get-Date).AddSeconds(30)
        while ((Get-Date) -lt $deadline) {
            try {
                $r = Invoke-WebRequest -Uri $TargetHealthUrl -UseBasicParsing -TimeoutSec 2
                if ($r.StatusCode -eq 200) {
                    Start-Process $TargetUrl | Out-Null
                    return
                }
            } catch {
                Start-Sleep -Milliseconds 350
            }
        }
    } -ArgumentList $HealthUrl, $BaseUrl
}

try {
    Set-Location -LiteralPath $ServerDir
    Write-Host "Starting Replay Studio in foreground (press Ctrl+C to stop)..." -ForegroundColor Yellow
    npx ts-node -T ai-training/replayServer.ts
} finally {
    if ($openJob) {
        try {
            Stop-Job -Job $openJob -ErrorAction SilentlyContinue
            Remove-Job -Job $openJob -Force -ErrorAction SilentlyContinue
        } catch {}
    }
}
