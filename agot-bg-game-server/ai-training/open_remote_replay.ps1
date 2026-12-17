param(
    [string]$RemoteHost = "210.28.134.32",
    [int]$RemotePort = 5080,
    [int]$LocalPort = 5081,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

Write-Host "[Remote Replay] Checking Replay Studio on $RemoteHost`:$RemotePort ..." -ForegroundColor Cyan

# Ensure Replay Studio is running on remote server
ssh -o BatchMode=yes $RemoteHost "bash /data1/ysy/agot/swords-and-ravens/agot-bg-game-server/ai-training/start_replay_linux.sh $RemotePort 0.0.0.0"

$DirectUrl = "http://${RemoteHost}:${RemotePort}/api/matches"
$TunnelUrl = "http://127.0.0.1:${LocalPort}"

$DirectOk = $false
try {
    $null = Invoke-RestMethod -Uri $DirectUrl -TimeoutSec 2
    $DirectOk = $true
} catch {
    $DirectOk = $false
}

if ($DirectOk) {
    $OpenUrl = "http://${RemoteHost}:${RemotePort}"
    Write-Host "[Remote Replay] Direct access works! Opening $OpenUrl" -ForegroundColor Green
    if (-not $NoBrowser) {
        Start-Process $OpenUrl
    }
    exit 0
}

Write-Host "[Remote Replay] Direct port $RemotePort not reachable from local network; opening SSH tunnel $TunnelUrl -> ${RemoteHost}:127.0.0.1:${RemotePort} ..." -ForegroundColor Yellow
Write-Host "[Remote Replay] Keep this terminal open while viewing replays (Ctrl+C to close tunnel)." -ForegroundColor Yellow

if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($url)
        Start-Sleep -Seconds 2
        Start-Process $url
    } -ArgumentList $TunnelUrl | Out-Null
}

ssh -N -L "${LocalPort}:127.0.0.1:${RemotePort}" $RemoteHost
