param([switch]$Resume)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$pythonPath = Join-Path $projectRoot '.venv\Scripts\python.exe'
$runPath = Join-Path $projectRoot 'runs\full_image_seed42'
foreach ($required in @($pythonPath, 'data/archives/train.zip', 'data/archives/val.zip')) {
    if (-not (Test-Path -LiteralPath $required)) { throw "Missing: $required" }
}
New-Item -ItemType Directory -Force -Path $runPath | Out-Null
$pidPath = Join-Path $runPath 'process.json'
if (Test-Path -LiteralPath $pidPath) {
    $previousRun = Get-Content -LiteralPath $pidPath | ConvertFrom-Json
    $existing = Get-Process -Id $previousRun.pid -ErrorAction SilentlyContinue
    if ($existing -and $existing.StartTime.ToUniversalTime().ToString('o') -eq $previousRun.started) {
        throw "Full-image training already runs (PID $($previousRun.pid))."
    }
}
if ((Test-Path -LiteralPath (Join-Path $runPath 'last.pt')) -and -not $Resume) {
    throw 'A checkpoint already exists. Use -Resume to continue.'
}
$trainingArgs = @('-u', '-m', 'cd_project.train', '--config', 'configs/full_image.json')
if ($Resume) { $trainingArgs += '--resume' }
$trainingProcess = Start-Process -FilePath $pythonPath -ArgumentList $trainingArgs -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $runPath 'stdout.log') -RedirectStandardError (Join-Path $runPath 'stderr.log') -PassThru
@{pid=$trainingProcess.Id; started=$trainingProcess.StartTime.ToUniversalTime().ToString('o')} | ConvertTo-Json | Set-Content -LiteralPath $pidPath
Write-Output "Full-image training started: PID $($trainingProcess.Id)"
Write-Output 'Progress: .\scripts\watch_training.ps1'
