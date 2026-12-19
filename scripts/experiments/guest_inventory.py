"""Run on the guest; omits hostname, user, addresses, tailnet names and credentials."""
import json
from pathlib import Path
import platform
import shutil
import subprocess
import time


def command(args):
    try:
        r=subprocess.run(args,capture_output=True,text=True,timeout=30)
        return {'exit':r.returncode,'stdout':r.stdout.strip(),'stderr':r.stderr.strip()[:800]}
    except (OSError,subprocess.TimeoutExpired) as e:
        return {'error':type(e).__name__}


if __name__=='__main__':
    disk=shutil.disk_usage(Path.cwd())
    data={'observed_unix':time.time(),'os':platform.system(),'release':platform.release(),
        'architecture':platform.machine(),'python':platform.python_version(),
        'gpu':command(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader']),
        'docker':command(['docker','version','--format','{{.Client.Version}} / {{.Server.Version}} {{.Server.Os}}/{{.Server.Arch}}']),
        'wsl':command(['wsl','--list','--verbose']) if platform.system()=='Windows' else 'not Windows',
        'disk_free_bytes':disk.free,'disk_total_bytes':disk.total,
        'tailscale_version':command(['tailscale','version']),
        'route_and_bandwidth':'owner must measure against host after private connection; no values inferred'}
    Path('guest-inventory.json').write_text(json.dumps(data,indent=2)+'\n')
    print('Wrote guest-inventory.json; review and remove custom WSL distribution names before sharing.')
