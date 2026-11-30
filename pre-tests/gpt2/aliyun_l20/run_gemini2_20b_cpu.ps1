param(
    [ValidateSet('Plan', 'Prepare', 'Run')]
    [string]$Action = 'Plan',
    [string]$RunId = ('gemini2-20b-processcpu-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
)

$ErrorActionPreference = 'Stop'
$experimentRoot = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$controller = Join-Path $PSScriptRoot 'cluster.py'
$planDirectory = Join-Path $experimentRoot ('local/gemini2-20b-cpu/' + $RunId)
$controllerAction = if ($Action -eq 'Prepare') { 'prepare' } else { 'run' }
$arguments = @(
    $controller, $controllerAction,
    '--run-id', $RunId,
    '--models', '20b', '--schemes', 'gemini', '--variants', 'sync',
    '--repeats', '1', '--train-iters', '5', '--warmup', '1', '--gpus', '8',
    '--seq-length', '1024', '--vocab-size', '50257',
    '--micro-batch', '4', '--global-batch', '32',
    '--pipeline-parallel', '4', '--precision', 'bf16',
    '--cpu-bind', '--profile-resources', '--profile-process-cpu',
    '--timeout', '1800', '--master-port', '19800'
)
if ($Action -eq 'Plan') {
    $arguments += @('--dry-run', '--plan-file', (Join-Path $planDirectory 'plan.json'))
}
Push-Location $experimentRoot
try {
    Write-Host "Gemini2 20B / four nodes x eight GPUs / synchronous complete checkpoint"
    Write-Host "Measure cycles 2-3; write only cycle 4; CPU includes all rank threads and idle time."
    & python @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Benchmark controller failed with exit code $LASTEXITCODE"
    }
    if ($Action -eq 'Run') {
        Write-Host "Local index: $(Join-Path $experimentRoot ('logs/aliyun-l20/' + $RunId + '/INDEX.md'))"
        Write-Host "CPU CSV: logs/aliyun-l20/$RunId/20b/repeat-01/gemini/sync/process-cpu.csv"
    }
} finally {
    Pop-Location
}
