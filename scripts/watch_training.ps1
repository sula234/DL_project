param([string]$RunPath = 'runs/full_image_seed42', [int]$RefreshSeconds = 5, [switch]$Once)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if (-not [System.IO.Path]::IsPathRooted($RunPath)) { $RunPath = Join-Path $projectRoot $RunPath }
function MetricValue($Metrics, [string]$Name, [bool]$Percent) {
    if ($null -eq $Metrics -or $null -eq $Metrics.$Name) { return '--' }
    if ($Percent) { return ('{0:F2}%' -f (100 * [double]$Metrics.$Name)) }
    return ('{0:F5}' -f [double]$Metrics.$Name)
}
while ($true) {
    $statusPath = Join-Path $RunPath 'status.json'
    $progressPath = Join-Path $RunPath 'progress.json'
    $status = $null
    $progress = $null
    if (Test-Path -LiteralPath $statusPath) { $status = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json }
    if (Test-Path -LiteralPath $progressPath) { $progress = Get-Content -LiteralPath $progressPath -Raw | ConvertFrom-Json }
    if (-not $Once) { Clear-Host }
    Write-Output 'BIT full-image training: 1024x1024, batch=1, AMP'
    Write-Output "Run: $RunPath"
    Write-Output 'Ctrl+C closes this monitor; training continues in the background.'
    if ($status) {
        Write-Output "State: $($status.state) | completed epochs: $($status.epoch)/$($status.maximum_epochs)"
        if ($null -ne $status.best_val_f1) { Write-Output ('Best validation F1: {0:F2}% at epoch {1}' -f (100 * $status.best_val_f1), $status.best_epoch) }
    }
    if ($progress) {
        Write-Output ('Current: epoch {0}, {1}, batch {2}/{3} ({4:F1}%)' -f $progress.epoch, $progress.phase, $progress.batch, $progress.total_batches, (100 * $progress.batch / $progress.total_batches))
        Write-Output ('Peak PyTorch VRAM: {0:F0} MiB' -f $progress.peak_vram_mib)
        $trainingMetrics = $null
        $validationMetrics = $null
        $trainingEpoch = $progress.epoch
        $validationEpoch = $status.epoch
        if ($progress.phase -eq 'train') {
            $trainingMetrics = $progress.running_metrics
            if ($status.last_metrics) {
                $validationMetrics = [pscustomobject]@{loss=$status.last_metrics.val_loss; precision=$status.last_metrics.val_precision; recall=$status.last_metrics.val_recall; f1=$status.last_metrics.val_f1; iou=$status.last_metrics.val_iou}
            }
        } else {
            $trainingMetrics = $progress.train_metrics
            $validationMetrics = $progress.running_metrics
            $validationEpoch = $progress.epoch
        }
        $rows = @()
        foreach ($item in @(@('Train', $trainingEpoch, $trainingMetrics), @('Validation', $validationEpoch, $validationMetrics))) {
            $metrics = $item[2]
            $rows += [pscustomobject]@{Split=$item[0]; Epoch=$item[1]; Loss=(MetricValue $metrics 'loss' $false); Precision=(MetricValue $metrics 'precision' $true); Recall=(MetricValue $metrics 'recall' $true); F1=(MetricValue $metrics 'f1' $true); IoU=(MetricValue $metrics 'iou' $true)}
        }
        $rows | Format-Table -AutoSize | Out-Host
        Write-Output 'Current-phase metrics are cumulative so far; the other split shows its latest available epoch.'
    } else { Write-Output 'Initializing; waiting for the first training batch...' }
    if ($Once -or $status.state -in @('completed', 'early_stopped', 'stopped', 'failed')) { break }
    $pidPath = Join-Path $RunPath 'process.json'
    if (Test-Path -LiteralPath $pidPath) {
        $processInfo = Get-Content -LiteralPath $pidPath -Raw | ConvertFrom-Json
        if (-not (Get-Process -Id $processInfo.pid -ErrorAction SilentlyContinue)) {
            Write-Output 'Training process is not running. Check stderr.log:'
            Get-Content -LiteralPath (Join-Path $RunPath 'stderr.log') -Tail 8
            break
        }
    }
    Start-Sleep -Seconds $RefreshSeconds
}
