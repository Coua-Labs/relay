param([Parameter(Mandatory)][ValidateSet('cpu','t4','a100','l4')][string]$Kind,[switch]$HighMemory)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$cli='.\private\colab-cli-win\Scripts\colab.exe'
$private='private/p3/input-bundle'
New-Item -ItemType Directory -Force $private | Out-Null
$runtime="se315-bundle-$Kind"
$node="se315-bundle-$Kind-"+(Get-Date -Format 'MMddHHmmss')
& $cli usage | Set-Content "$private/$Kind-usage-before.log"
if($LASTEXITCODE -ne 0){throw 'Account usage check failed'}
$opts=if($Kind -eq 'cpu'){@()}else{@('--gpu',$Kind.ToUpperInvariant())}
if ($HighMemory) { $opts+='--high-mem' }
& $cli new @opts -s $runtime
if($LASTEXITCODE -ne 0){throw 'Runtime allocation failed'}
try {
    if ($Kind -ne 'cpu') {
        @"
import subprocess
gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
if not any('$($Kind.ToUpperInvariant())' in line.split(',')[0].split() for line in gpu.splitlines()):
    raise RuntimeError('Unexpected GPU: '+gpu)
print(gpu)
"@ | & $cli exec -s $runtime --timeout 30
        if ($LASTEXITCODE -ne 0) { throw 'Allocated GPU verification failed' }
    }
    & $cli upload -s $runtime evidence/adaptive/colab-one-step/se315_colab_link.py /content/se315_colab_link.py
    if($LASTEXITCODE -ne 0){throw 'Tailscale launcher upload failed'}
    @"
import runpy,sys
sys.argv=['se315_colab_link.py','start','$node']
_ = runpy.run_path('/content/se315_colab_link.py',run_name='__main__')
"@ | & $cli exec -s $runtime --timeout 45
    if($LASTEXITCODE -ne 0){throw 'Tailscale device launch failed'}
    & $cli download -s $runtime /content/se315/approve.txt "$private/$Kind-current-approval.txt"
    if($LASTEXITCODE -ne 0){throw 'Approval shortcut unavailable'}
    $url=(Get-Content "$private/$Kind-current-approval.txt" -Raw).Trim()
    if($url -notmatch '^https://login\.tailscale\.com/a/[A-Za-z0-9-]+$'){throw 'Invalid approval URL'}
    Set-Content "$private/$Kind-node.txt" -Value $node -Encoding ASCII
    "$Kind $node $url"
} catch {
    & $cli stop -s $runtime
    throw
}
