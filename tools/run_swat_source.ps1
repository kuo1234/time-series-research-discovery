$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dir = Join-Path $root 'experiments/swat_kaggle'
New-Item -ItemType Directory -Force $dir | Out-Null
$output = Join-Path $dir 'inputs'
$env:CUDA_VISIBLE_DEVICES = ''
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$clock = [Diagnostics.Stopwatch]::StartNew()
$p = Start-Process 'C:/Python314/python.exe' -ArgumentList @('tools/acquire_swat_kaggle.py','--out',$output) -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $dir 'acquire.stdout.txt') -RedirectStandardError (Join-Path $dir 'acquire.stderr.txt')
$peak = 0L
$stop = $null
while (-not $p.HasExited) {
    $p.Refresh()
    $peak = [Math]::Max($peak,$p.PeakWorkingSet64)
    if ($peak -ge 2GB -or $clock.Elapsed.TotalSeconds -ge 1800) {
        $stop = 'Resource cap'; Stop-Process -Id $p.Id -Force; break
    }
    Start-Sleep -Milliseconds 100
}
$p.WaitForExit()
$clock.Stop()
[ordered]@{wall_seconds=$clock.Elapsed.TotalSeconds; peak_working_set_bytes=$peak; exit_code=$p.ExitCode; stopped=$stop; polling_ms=100; model_calls=0; training_calls=0} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $dir 'acquire_resources.json') -Encoding utf8
if (Test-Path -LiteralPath (Join-Path $output 'acquisition-ledger.json')) {
    Copy-Item -LiteralPath (Join-Path $output 'acquisition-ledger.json') -Destination (Join-Path $dir 'acquisition-ledger.json')
}
Get-Content -LiteralPath (Join-Path $dir 'acquire.stderr.txt')
if ($stop -or $p.ExitCode -ne 0) { throw 'Acquisition failed; preserve ledger and logs' }
