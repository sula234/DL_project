param([switch]$Resume)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Create .venv and install requirements first.' }
$runPath = Join-Path $projectRoot 'runs\baseline_seed42'
New-Item -ItemType Directory -Force -Path $runPath | Out-Null
$pidPath = Join-Path $runPath 'process.json'
if (Test-Path -LiteralPath $pidPath) {
    $previousRun = Get-Content -LiteralPath $pidPath | ConvertFrom-Json
    $existing = Get-Process -Id $previousRun.pid -ErrorAction SilentlyContinue
    if ($existing -and $existing.StartTime.ToUniversalTime().ToString('o') -eq $previousRun.started) {
        throw "Baseline is already running (PID $($previousRun.pid))."
    }
}
$trainingArgs = @('-u', '-m', 'cd_project.train', '--config', 'configs/baseline.json')
if ($Resume) { $trainingArgs += '--resume' }
$trainingProcess = Start-Process -FilePath $pythonPath -ArgumentList $trainingArgs -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $runPath 'stdout.log') -RedirectStandardError (Join-Path $runPath 'stderr.log') -PassThru
@{pid=$trainingProcess.Id; started=$trainingProcess.StartTime.ToUniversalTime().ToString('o')} | ConvertTo-Json | Set-Content -LiteralPath $pidPath
Write-Output "Baseline started: PID $($trainingProcess.Id). Progress: runs/baseline_seed42/stdout.log"
