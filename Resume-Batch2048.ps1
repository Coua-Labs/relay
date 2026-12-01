$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$cli = '.\private\colab-cli-win\Scripts\colab.exe'
$session = 'se315-batch2048'
$ts = 'C:\Program Files\Tailscale\tailscale.exe'
$private = 'private/p3/batch2048'
$out = 'evidence/adaptive/batch2048'

try {
    $deadline = (Get-Date).AddMinutes(10)
    $online = $false
    while ((Get-Date) -lt $deadline) {
        $state = (& $ts status --json | ConvertFrom-Json)
        $peer = $state.Peer.PSObject.Properties.Value | Where-Object HostName -eq 'se315-colab-batch2048'
        if ($peer.Online) { $online = $true; break }
        Start-Sleep -Seconds 3
    }
    if (-not $online) { throw 'Replacement T4 approval was not observed within ten minutes.' }
    & $cli upload -s $session private/p3/colab-wan-six/native.zip /content/se315/native.zip
    if ($LASTEXITCODE -ne 0) { throw 'Native worker upload failed' }
    @'
from pathlib import Path
from zipfile import ZipFile
import os, shutil, subprocess, sys
r=Path('/content/se315')
with ZipFile(r/'native.zip') as z:
    z.extractall(r)
shutil.copyfile('/content/se315_colab_link.py',r/'se315_colab_link.py')
uv=shutil.which('uv')
if not uv:
    subprocess.check_call([sys.executable,'-m','pip','install','--quiet','uv'])
cmd=[uv] if uv else [sys.executable,'-m','uv']
subprocess.check_call(cmd+['venv','--python','3.11.12','--managed-python',str(r/'venv')])
p=str(r/'venv/bin/python')
subprocess.check_call(cmd+['pip','sync','--python',p,'--extra-index-url','https://download.pytorch.org/whl/cu128','--index-strategy','unsafe-best-match',str(r/'requirements.lock')])
result=subprocess.run([p,'-u',str(r/'native.py'),'preload'],capture_output=True,text=True,
    env=dict(os.environ,HF_HUB_DISABLE_XET='1',HF_HUB_DISABLE_TELEMETRY='1'))
print(result.stdout)
if result.returncode: raise RuntimeError(result.stderr)
'@ | & $cli exec -s $session --timeout 480
    if ($LASTEXITCODE -ne 0) { throw 'Pinned T4 worker preparation failed' }
    python -u batch2048.py
    if ($LASTEXITCODE -ne 0) { throw "Batch-2048 runner exited $LASTEXITCODE" }
} catch {
    $_.Exception.Message | Set-Content "$out/retry-lifecycle.log"
    & $cli stop -s $session *> "$private/retry-cleanup.log"
    throw
} finally {
    python -u batch2048_report.py --audit
}
