param([Parameter(Mandatory=$true)][ValidateSet('prepare','audit','summary')][string]$Phase)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$dir=Join-Path $root 'experiments/swat_p1c'
$logDir=Join-Path $dir 'resources'
New-Item -ItemType Directory -Force $logDir | Out-Null
$previous=0.0
Get-ChildItem -LiteralPath $logDir -Filter '*.json' | ForEach-Object {
    $previous+=(Get-Content -LiteralPath $_.FullName -Raw|ConvertFrom-Json).wall_seconds
}
if($previous -ge 1800){throw 'Cumulative time budget exhausted'}
$prefix=Join-Path $logDir ([DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfff')+'-'+$Phase)
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$clock=[Diagnostics.Stopwatch]::StartNew()
$arguments=if($Phase -eq 'summary'){@('-m','tools.swat_p1c_summary')}else{@('-m','tools.swat_p1c',$Phase)}
$p=Start-Process 'C:/Python314/python.exe' -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput "$prefix.stdout.txt" -RedirectStandardError "$prefix.stderr.txt"
$peak=0L;$diskPeak=0L;$reason=$null;$ticks=0
while(-not $p.HasExited){
    $p.Refresh();$peak=[Math]::Max($peak,$p.PeakWorkingSet64)
    if($ticks%10 -eq 0){
        $disk=(Get-ChildItem -LiteralPath $dir -File -Recurse|Measure-Object Length -Sum).Sum
        $diskPeak=[Math]::Max($diskPeak,[long]$disk)
    }
    if($peak -ge 2GB -or $diskPeak -ge 2GB -or ($previous+$clock.Elapsed.TotalSeconds) -ge 1800){
        $reason='Resource limit';Stop-Process -Id $p.Id -Force;break
    }
    $ticks++;Start-Sleep -Milliseconds 100
}
$p.WaitForExit();$clock.Stop()
$disk=(Get-ChildItem -LiteralPath $dir -File -Recurse|Measure-Object Length -Sum).Sum
$diskPeak=[Math]::Max($diskPeak,[long]$disk)
[ordered]@{phase=$Phase;wall_seconds=$clock.Elapsed.TotalSeconds;cumulative_wall_seconds=$previous+$clock.Elapsed.TotalSeconds;peak_working_set_bytes=$peak;new_disk_peak_bytes=$diskPeak;stopped=$reason;exit_code=$p.ExitCode;poll_ms=100;disk_poll_ms=1000;model_calls=0;training_calls=0;network_bytes=0}|ConvertTo-Json|Set-Content -LiteralPath "$prefix.json" -Encoding utf8
Get-Content -LiteralPath "$prefix.stdout.txt"
Get-Content -LiteralPath "$prefix.stderr.txt"
if($reason -or $p.ExitCode -ne 0){throw 'P1c phase failed; preserve logs and scratch, no automatic rerun'}
