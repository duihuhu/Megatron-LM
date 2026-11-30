param(
    [ValidateSet('Plan', 'Launch', 'Prepare', 'Run', 'All')]
    [string]$Stage = 'Plan',
    [string]$RunId = 'aws-p4d-14b-save-parity-20261119-run01'
)
$ErrorActionPreference = 'Stop'
$taskRoot = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
Push-Location $taskRoot
$transcriptDirectory = Join-Path $taskRoot ('logs/aws-a100/' + $RunId + '-setup')
New-Item -ItemType Directory -Path $transcriptDirectory -Force | Out-Null
Start-Transcript -Path (Join-Path $transcriptDirectory ((Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')) | Out-Null
function Invoke-BenchmarkPython {
    param([string[]]$ToolArguments)
    & python -X utf8 @ToolArguments
    if ($LASTEXITCODE -ne 0) { throw "Python stage failed ($LASTEXITCODE): $ToolArguments" }
}
try {
    if ($Stage -eq 'Plan') {
        Invoke-BenchmarkPython -ToolArguments @('pre-tests/gpt2/aws_p4d/launch.py', 'plan')
        Invoke-BenchmarkPython -ToolArguments @('pre-tests/gpt2/aws_p4d/experiment.py', 'plan', '--run-id', $RunId)
    }
    if ($Stage -in @('Launch', 'All')) {
        # Fails immediately before the booked block becomes active; no on-demand fallback.
        Invoke-BenchmarkPython -ToolArguments @('pre-tests/gpt2/aws_p4d/launch.py', 'launch')
        Invoke-BenchmarkPython -ToolArguments @('pre-tests/gpt2/aws_p4d/launch.py', 'wait')
        Invoke-BenchmarkPython -ToolArguments @('pre-tests/gpt2/aws_p4d/launch.py', 'discover', '--allocate-addresses')
    }
    if ($Stage -in @('Prepare', 'All')) {
        Invoke-BenchmarkPython -ToolArguments @('pre-tests/gpt2/aws_p4d/experiment.py', 'bootstrap')
        Invoke-BenchmarkPython -ToolArguments @('pre-tests/gpt2/aws_p4d/experiment.py', 'prepare')
    }
    if ($Stage -in @('Run', 'All')) {
        Invoke-BenchmarkPython -ToolArguments @('pre-tests/gpt2/aws_p4d/experiment.py', 'run', '--run-id', $RunId)
    }
} finally {
    Stop-Transcript | Out-Null
    Pop-Location
}
