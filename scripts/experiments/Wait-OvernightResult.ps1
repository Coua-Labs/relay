param([Parameter(Mandatory)][int]$RunnerPid, [switch]$Fullspeed, [switch]$Batch2048)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (Get-Process -Id $RunnerPid -ErrorAction SilentlyContinue) {
    Wait-Process -Id $RunnerPid -ErrorAction SilentlyContinue
}

$evidence = if ($Batch2048) { 'evidence/adaptive/batch2048' } elseif ($Fullspeed) { 'evidence/adaptive/fullspeed' } else { 'evidence/adaptive/overnight' }
$runtime = if ($Batch2048) { 'se315-batch2048' } elseif ($Fullspeed) { 'se315-fullspeed-t4' } else { 'se315-wan-overnight' }
$cli = '.\private\colab-cli-win\Scripts\colab.exe'
if (-not (Test-Path "$evidence/usage-final.json")) {
    & $cli stop -s $runtime | Set-Content "$evidence/emergency-cleanup.log"
}

if ($Batch2048) {
    python -u batch2048_report.py --audit
} elseif ($Fullspeed) {
    python -u fullspeed_report.py --audit
} else {
    python -u overnight_finish.py
}
exit $LASTEXITCODE
