param([string]$Python = 'py')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
function Run-Checked { param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $Exe" }
}
$baseArgs = if ($Python -eq 'py') { @('-3.10') } else { @() }
foreach ($name in @('.eagle2-venv', '.venv')) {
    if (-not (Test-Path "$name\Scripts\python.exe")) {
        Run-Checked $Python ($baseArgs + @('-m','venv',$name))
    }
    $exe = Join-Path $PSScriptRoot "$name\Scripts\python.exe"
    Run-Checked $exe @('-m','pip','install','--index-url','https://download.pytorch.org/whl/cu124','torch==2.6.0+cu124','torchvision==0.21.0+cu124')
    $requirements = if ($name -eq '.eagle2-venv') { 'requirements-eagle.txt' } else { 'requirements-locate.txt' }
    Run-Checked $exe @('-m','pip','install','-r',$requirements)
    if ($name -eq '.venv') {
        Run-Checked $exe @('-m','pip','install','wheels/bitsandbytes-0.48.2-py3-none-win_amd64.whl')
    }
    Run-Checked $exe @('-c','import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name())')
}
Write-Host 'Ready. Run .\start.ps1'
