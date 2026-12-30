$ErrorActionPreference = 'Continue'
chcp 65001 > $null
$env:PYTHONIOENCODING = 'utf-8'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $root
$py = $env:PYTHON
if (-not $py) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { $py = $cmd.Source }
}
if (-not $py) {
    throw 'Python not found. Install requirements.txt and set $env:PYTHON to the Python 3.11 interpreter path.'
}
$logDir = Join-Path $root 'results\logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir 'full_rerun_console.log'
if (Test-Path -LiteralPath $log) { Remove-Item -LiteralPath $log -Force }

function Invoke-Step {
    param([string]$Label, [string[]]$PyArgs)
    $stamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    $line = "[$stamp] === $Label ==="
    Write-Host $line
    Add-Content -LiteralPath $log -Value $line -Encoding utf8
    & $py @PyArgs 2>&1 | Tee-Object -FilePath $log -Append
    $code = $LASTEXITCODE
    $status = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] === END $Label exit=$code ==="
    Write-Host $status
    Add-Content -LiteralPath $log -Value $status -Encoding utf8
}

Invoke-Step '0 smoke_test_training.py' @('src\smoke_test_training.py')
Invoke-Step '1 mind_data.py' @('src\mind_data.py')
Invoke-Step '2 run_development.py p1' @('src\run_development.py','p1')
Invoke-Step '3 run_development.py p2' @('src\run_development.py','p2')
Invoke-Step '4 run_development.py late' @('src\run_development.py','late')
Invoke-Step '5 run_data_size.py' @('src\run_data_size.py')
Invoke-Step '6 run_final.py' @('src\run_final.py')
Invoke-Step '7 analyze_diagnostics.py' @('src\analyze_diagnostics.py')
Invoke-Step '8 run_posthoc_content_dual.py' @('src\run_posthoc_content_dual.py')
Invoke-Step '9 run_step_control.py' @('src\run_step_control.py')
Invoke-Step '10 plot_reproduction.py' @('src\plot_reproduction.py')
Invoke-Step '11 make_report.py' @('src\make_report.py')
Invoke-Step '12 validate_results.py' @('src\validate_results.py')
Invoke-Step '13 package_submission.py' @('src\package_submission.py')

$done = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] === ALL STEPS FINISHED ==="
Write-Host $done
Add-Content -LiteralPath $log -Value $done -Encoding utf8