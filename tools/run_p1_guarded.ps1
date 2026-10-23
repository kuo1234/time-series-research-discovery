param(
    [Parameter(Mandatory=$true)][ValidateSet('acquire','lock','audit')][string]$Phase,
    [Parameter(Mandatory=$true)][string]$OutputDirectory,
    [string]$ManifestSha256
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$out = [IO.Path]::GetFullPath($OutputDirectory)
$logRoot = Join-Path $root 'experiments/frozen_clip_p1/resource_logs'
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
$priorSeconds = 0.0
Get-ChildItem -LiteralPath $logRoot -Filter '*.json' | ForEach-Object {
    $priorSeconds += (Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json).wall_seconds
}
if ($priorSeconds -ge 1800) { throw 'Cumulative execution budget exhausted' }
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfff')
$prefix = Join-Path $logRoot "$stamp-$Phase"
$arguments = @('tools/p1_preflight.py', $Phase, '--out', $out)
if ($Phase -eq 'audit') {
    if ($ManifestSha256 -notmatch '^[0-9a-f]{64}$') { throw 'Manifest hash required' }
    $arguments += @('--manifest-sha256', $ManifestSha256)
}
# Paths in this workspace contain no spaces. Reject rather than silently misquote.
if (($arguments | Where-Object { $_ -match '[\s"]' }).Count) { throw 'Arguments require unsupported quoting' }
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$clock = [Diagnostics.Stopwatch]::StartNew()
$process = Start-Process -FilePath 'C:/Python314/python.exe' -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput "$prefix.stdout.txt" -RedirectStandardError "$prefix.stderr.txt"
$peak = 0L
$stopped = $null
while (-not $process.HasExited) {
    $process.Refresh()
    $peak = [Math]::Max($peak, $process.PeakWorkingSet64)
    if ($peak -ge 2GB -or ($priorSeconds + $clock.Elapsed.TotalSeconds) -ge 1800) {
        $stopped = 'Resource cap reached'
        Stop-Process -Id $process.Id -Force
        break
    }
    Start-Sleep -Milliseconds 100
}
$process.WaitForExit()
$clock.Stop()
[ordered]@{
    phase=$Phase; started_utc=$stamp; wall_seconds=$clock.Elapsed.TotalSeconds
    cumulative_wall_seconds=$priorSeconds + $clock.Elapsed.TotalSeconds
    peak_working_set_bytes=$peak; rss_limit_bytes=2GB; wall_limit_seconds=1800
    exit_code=$process.ExitCode; stopped=$stopped; polling_interval_ms=100
    command_arguments=$arguments; python='C:/Python314/python.exe'
} | ConvertTo-Json | Set-Content -LiteralPath "$prefix.json" -Encoding utf8
Get-Content -LiteralPath "$prefix.stdout.txt"
Get-Content -LiteralPath "$prefix.stderr.txt"
if ($stopped -or $process.ExitCode -ne 0) { throw "P1 $Phase failed; logs preserved at $prefix" }
