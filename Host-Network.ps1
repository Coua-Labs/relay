param([string]$Name = 'adaptive-final')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$ts = 'C:\Program Files\Tailscale\tailscale.exe'
if (-not (Test-Path -LiteralPath $ts)) {
    if (Get-Process winget,msiexec -ErrorAction SilentlyContinue) {
        Write-Host 'Finish the pending Tailscale installer / Windows administrator approval. Waiting for it locally...'
        while (-not (Test-Path -LiteralPath $ts)) { Start-Sleep -Seconds 2 }
    } else {
        winget install --exact --id Tailscale.Tailscale --silent --accept-source-agreements --accept-package-agreements
    }
}
if (-not (Test-Path -LiteralPath $ts)) { throw 'Tailscale installation did not complete. Install it from https://tailscale.com/download/windows and reopen this shortcut.' }
$ErrorActionPreference = 'Continue'
$state = (& $ts status --json 2>$null) | ConvertFrom-Json
if ($state.BackendState -ne 'Running') {
    Write-Host 'Complete Tailscale sign-in locally. Authentication links remain on this computer.'
    & $ts up
}
python p3_network.py --name $Name
if ($LASTEXITCODE -ne 0) {
    $approvalLog=Join-Path $PSScriptRoot 'private\p3\tailscale-serve.log'
    if (Test-Path -LiteralPath $approvalLog) {
        $approval=[regex]::Match([IO.File]::ReadAllText($approvalLog),'https://login\.tailscale\.com/\S+').Value
        if ($approval) {
            Write-Host 'Approve Serve/HTTPS in your local browser. The approval link stays on this PC.'
            Start-Process $approval
            Read-Host 'After approving Serve, press Enter to verify HTTPS' | Out-Null
            python p3_network.py --name $Name
        }
    }
}
Write-Host 'If HTTPS enablement is requested, enable HTTPS certificates in the tailnet DNS settings and reopen this shortcut.'
Read-Host 'Press Enter to close' | Out-Null
