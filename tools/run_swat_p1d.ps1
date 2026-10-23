param([Parameter(Mandatory=$true)][ValidateSet('freeze','run')][string]$Phase)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$dir=Join-Path $root 'experiments/swat_p1d'
$logs=Join-Path $dir 'resources'
New-Item -ItemType Directory -Force $logs|Out-Null
$prior=0.0
Get-ChildItem -LiteralPath $logs -Filter '*.json'|ForEach-Object{$prior+=(Get-Content -LiteralPath $_.FullName -Raw|ConvertFrom-Json).wall_seconds}
if($prior -ge 1800){throw 'Time budget exhausted'}
$prefix=Join-Path $logs ([DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfff')+'-'+$Phase)
$env:CUDA_VISIBLE_DEVICES='';$env:OPENBLAS_NUM_THREADS='1';$env:OMP_NUM_THREADS='1'
$clock=[Diagnostics.Stopwatch]::StartNew()
$p=Start-Process 'C:/Python314/python.exe' -ArgumentList @('-m','tools.swat_p1d',$Phase) -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput "$prefix.stdout.txt" -RedirectStandardError "$prefix.stderr.txt"
$peak=0L;$diskPeak=0L;$reason=$null;$ticks=0
while(-not $p.HasExited){
    $p.Refresh();$peak=[Math]::Max($peak,$p.PeakWorkingSet64)
    if($ticks%10 -eq 0){$size=(Get-ChildItem -LiteralPath $dir -Recurse -File|Measure-Object Length -Sum).Sum;$diskPeak=[Math]::Max($diskPeak,[long]$size)}
    if($peak -ge 2GB -or $diskPeak -ge 2GB -or ($prior+$clock.Elapsed.TotalSeconds) -ge 1800){$reason='Resource cap';Stop-Process -Id $p.Id -Force;break}
    $ticks++;Start-Sleep -Milliseconds 100
}
$p.WaitForExit();$clock.Stop()
$diskPeak=[Math]::Max($diskPeak,[long](Get-ChildItem -LiteralPath $dir -Recurse -File|Measure-Object Length -Sum).Sum)
[ordered]@{phase=$Phase;wall_seconds=$clock.Elapsed.TotalSeconds;cumulative_wall_seconds=$prior+$clock.Elapsed.TotalSeconds;peak_working_set_bytes=$peak;new_disk_peak_bytes=$diskPeak;exit_code=$p.ExitCode;stopped=$reason;poll_ms=100;disk_poll_ms=1000;network_bytes=0;model_calls=0;training_calls=0}|ConvertTo-Json|Set-Content -LiteralPath "$prefix.json" -Encoding utf8
Get-Content -LiteralPath "$prefix.stdout.txt"
Get-Content -LiteralPath "$prefix.stderr.txt"
if($reason -or $p.ExitCode -ne 0){throw 'P1d phase failed; preserve evidence, no automatic rerun'}
