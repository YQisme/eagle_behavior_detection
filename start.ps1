param([switch]$PreloadLocate)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
foreach ($envName in @('.eagle2-venv','.venv')) {
    if (-not (Test-Path "$envName\Scripts\python.exe")) { throw 'Run setup.ps1 first.' }
}
$configPath = Join-Path $PSScriptRoot 'camera_config.json'
if (-not (Test-Path -LiteralPath $configPath -PathType Leaf)) { throw 'Missing camera_config.json.' }
try { $cameraConfig = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json }
catch { throw 'Invalid JSON in camera_config.json.' }
if ($cameraConfig.rtsp_url -isnot [string] -or $cameraConfig.rtsp_url -notmatch '^rtsps?://[^\s]+$') {
    throw 'Set a valid rtsp_url in camera_config.json.'
}
$env:LOCATE_RTSP_URL = $cameraConfig.rtsp_url
if (Get-NetTCPConnection -LocalPort 7861 -State Listen -ErrorAction SilentlyContinue) { throw 'Port 7861 is already in use; stop the previous service first.' }
if (Get-NetTCPConnection -LocalPort 7865 -State Listen -ErrorAction SilentlyContinue) { throw 'Port 7865 is already in use; stop the previous LocateAnything service first.' }
if ($PreloadLocate) {
    $cameraUrl = $env:LOCATE_RTSP_URL
    Remove-Item Env:LOCATE_RTSP_URL
    try {
        Start-Process -FilePath "$PSScriptRoot\.venv\Scripts\python.exe" -ArgumentList 'locate_demo.py','--port','7865','--mode','4bit' -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -RedirectStandardOutput "$PSScriptRoot\locate-resident.stdout.log" -RedirectStandardError "$PSScriptRoot\locate-resident.stderr.log"
    } finally { $env:LOCATE_RTSP_URL = $cameraUrl }
}
try {
    Write-Host 'Open http://127.0.0.1:7861 after the service starts.'
    & "$PSScriptRoot\.eagle2-venv\Scripts\python.exe" eagle_video_live.py
} finally { Remove-Item Env:LOCATE_RTSP_URL -ErrorAction SilentlyContinue }
