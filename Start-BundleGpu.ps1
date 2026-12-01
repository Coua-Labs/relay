param([Parameter(Mandatory)][ValidateSet('t4','a100','l4')][string]$Kind,[switch]$Matched)
$ErrorActionPreference = 'Stop'
if ($Matched -and $Kind -ne 't4') { throw '-Matched is the T4 fallback comparison' }
Set-Location -LiteralPath $PSScriptRoot
$cli = '.\private\colab-cli-win\Scripts\colab.exe'
$runtime = "se315-bundle-$Kind"
$node = (Get-Content "private/p3/input-bundle/$Kind-node.txt" -Raw).Trim()
$ts = 'C:\Program Files\Tailscale\tailscale.exe'
$started = $false
try {
    $deadline=(Get-Date).AddMinutes(25)
    while ((Get-Date) -lt $deadline) {
        $state=(& $ts status --json | ConvertFrom-Json)
        $peer=$state.Peer.PSObject.Properties.Value | Where-Object {$_.HostName -eq $node -and $_.Online}
        if ($peer.Online) { break }
        Start-Sleep -Seconds 3
    }
    if (-not $peer.Online) { throw 'GPU approval wait expired' }
    & $cli upload -s $runtime private/p3/colab-wan-six/native.zip /content/se315/native.zip
    if($LASTEXITCODE -ne 0){throw 'GPU worker upload failed'}
    @'
from pathlib import Path
from zipfile import ZipFile
import os, shutil, subprocess, sys
r=Path('/content/se315')
with ZipFile(r/'native.zip') as z: z.extractall(r)
shutil.copyfile('/content/se315_colab_link.py',r/'se315_colab_link.py')
uv=shutil.which('uv')
if not uv: subprocess.check_call([sys.executable,'-m','pip','install','--quiet','uv'])
c=[uv] if uv else [sys.executable,'-m','uv']
subprocess.check_call(c+['venv','--python','3.11.12','--managed-python',str(r/'venv')])
p=str(r/'venv/bin/python')
subprocess.check_call(c+['pip','sync','--python',p,'--extra-index-url','https://download.pytorch.org/whl/cu128',
                         '--index-strategy','unsafe-best-match',str(r/'requirements.lock')])
q=subprocess.run([p,'-u',str(r/'native.py'),'preload'],capture_output=True,text=True,
     env=dict(os.environ,HF_HUB_DISABLE_XET='1',HF_HUB_DISABLE_TELEMETRY='1'))
print(q.stdout,flush=True)
if q.returncode: raise RuntimeError(q.stderr)
'@ | & $cli exec -s $runtime --timeout 480
    if($LASTEXITCODE -ne 0){throw 'Pinned GPU preparation failed'}
    $started=$true
    $suite=if($Matched){'t4-matched'}else{$Kind}
    python -u bundle_gpu.py $suite
    exit $LASTEXITCODE
} finally {
    if (-not $started) { & $cli stop -s $runtime }
}
