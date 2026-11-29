param([Parameter(Mandatory)][int]$RunnerPid)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (Get-Process -Id $RunnerPid -ErrorAction SilentlyContinue) {
    Wait-Process -Id $RunnerPid -ErrorAction SilentlyContinue
}

$evidence = 'evidence/adaptive/overnight'
$cli = '.\private\colab-cli-win\Scripts\colab.exe'
if (-not (Test-Path "$evidence/usage-final.json")) {
    & $cli stop -s se315-wan-overnight | Set-Content "$evidence/emergency-cleanup.log"
}

python -u overnight_finish.py
exit $LASTEXITCODE
