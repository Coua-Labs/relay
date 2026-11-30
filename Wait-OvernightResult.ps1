param([Parameter(Mandatory)][int]$RunnerPid, [switch]$Fullspeed)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (Get-Process -Id $RunnerPid -ErrorAction SilentlyContinue) {
    Wait-Process -Id $RunnerPid -ErrorAction SilentlyContinue
}

$evidence = if ($Fullspeed) { 'evidence/adaptive/fullspeed' } else { 'evidence/adaptive/overnight' }
$runtime = if ($Fullspeed) { 'se315-fullspeed-t4' } else { 'se315-wan-overnight' }
$cli = '.\private\colab-cli-win\Scripts\colab.exe'
if (-not (Test-Path "$evidence/usage-final.json")) {
    & $cli stop -s $runtime | Set-Content "$evidence/emergency-cleanup.log"
}

if ($Fullspeed) {
    python -u fullspeed_report.py --audit
} else {
    python -u overnight_finish.py
}
exit $LASTEXITCODE
