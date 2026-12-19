[CmdletBinding()]
param([ValidatePattern('^[a-z0-9][a-z0-9-]{0,39}$')][string]$Name = 'friend-final')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

if (Test-Path -LiteralPath "artifacts/jobs/p3-$Name/host.json") {
    python p3_host.py resume --name $Name
} else {
    python p3_host.py create --name $Name --port 8871 --steps 6 --policy equal --global-batch 8 --prefetch off
}
if ($LASTEXITCODE -ne 0) { throw 'Host coordinator setup failed.' }

python p3_network.py --name $Name
if ($LASTEXITCODE -ne 0) { throw 'Private HTTPS verification failed. Resolve the displayed host action, then run this command again.' }
python p3_host.py bundle
if ($LASTEXITCODE -ne 0) { throw 'Friend launcher packaging failed.' }

Write-Host "Send dist/relay-friend.zip and private/p3/$Name-guest.invite to your friend through a trusted private channel."
Write-Host 'The friend also needs the Tailscale host-device share. This window will run the host worker.'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Join-Relay.ps1 -InviteFile "private/p3/$Name-host.invite" -Cache artifacts/p3-cache/host
exit $LASTEXITCODE
