"""Allocate a fresh T4 and prepare its local owner-approval shortcut."""

import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
from zipfile import ZipFile


P=Path('private/p3/overnight-wan')
CLI='private/colab-cli-win/Scripts/colab.exe'
RUNTIME='se315-wan-overnight'
SOURCES=Path('evidence/adaptive/colab-wan-six')
TRANSPORT=Path('evidence/adaptive/colab-one-step/se315_colab_link.py')


def call(*args, **kwargs):
    return subprocess.run([CLI,*args],check=True,timeout=kwargs.pop('timeout',90),**kwargs)


def remote(code, seconds=120):
    call('exec','-s',RUNTIME,'--timeout',str(seconds),input=code.encode(),timeout=seconds+90)


def main():
    P.mkdir(parents=True,exist_ok=True)
    baseline=P/'usage-before.log'
    if not baseline.exists():
        baseline.write_bytes(call('usage',capture_output=True).stdout)
    if time.time()-baseline.stat().st_mtime>=7.9*3600:
        raise SystemExit('Original eight-hour budget elapsed. A new experiment needs a new approved budget.')
    call('new','--gpu','T4','-s',RUNTIME,timeout=210)
    try:
        call('upload','-s',RUNTIME,str(TRANSPORT),'/content/se315_colab_link.py')
        remote("import runpy,sys\nsys.argv=['se315_colab_link.py','start','se315-colab-overnight']\n"
               "_ = runpy.run_path('/content/se315_colab_link.py',run_name='__main__')")
        approval=P/'approve-private.txt'
        call('download','-s',RUNTIME,'/content/se315/approve.txt',str(approval))
        url=approval.read_text().strip()
        assert re.fullmatch(r'https://login\.tailscale\.com/a/[A-Za-z0-9-]+',url)
        shortcut=P/'Approve-Overnight-T4.url'
        shortcut.write_text('[InternetShortcut]\nURL='+url+'\n',encoding='ascii')
        print('Approve the temporary T4 here:',shortcut.resolve(),flush=True)
        manifest=json.loads(Path('evidence/manifest.json').read_bytes())
        hashes=json.loads(Path('evidence/adaptive/release-verification.json').read_bytes())['source_sha256']
        static={'source':manifest['source'],'files':[f for f in manifest['files']
                if 'guest' in f['roles'] and not f['path'].startswith('data/')]}
        archive=P/'native.zip'
        with ZipFile(archive,'w') as bundle:
            for name in ('train.py','worker.py','prepare.py','adaptive_worker.py'):
                assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==hashes[name]
                bundle.write(name,name)
            bundle.write('requirements.lock','requirements.lock')
            bundle.write(SOURCES/'native.py','native.py')
            bundle.write('artifacts/qwen/source.json','cache/source.json')
            bundle.writestr('static.json',json.dumps(static))
        call('upload','-s',RUNTIME,str(archive),'/content/se315/native.zip')
        remote("""
from pathlib import Path
from zipfile import ZipFile
import os, shutil, subprocess, sys
root=Path('/content/se315')
with ZipFile(root/'native.zip') as z:
    z.extractall(root)
shutil.copyfile('/content/se315_colab_link.py',root/'se315_colab_link.py')
env=dict(os.environ,HF_HUB_DISABLE_XET='1',HF_HUB_DISABLE_TELEMETRY='1',
         TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8')
uv=shutil.which('uv')
if not uv:
    subprocess.check_call([sys.executable,'-m','pip','install','--quiet','uv'])
launcher=[uv] if uv else [sys.executable,'-m','uv']
subprocess.check_call(launcher+['venv','--python','3.11.12','--managed-python',str(root/'venv')])
python=str(root/'venv/bin/python')
subprocess.check_call(launcher+['pip','sync','--python',python,'--extra-index-url',
                               'https://download.pytorch.org/whl/cu128','--index-strategy','unsafe-best-match',
                               str(root/'requirements.lock')])
result=subprocess.run([python,'-u',str(root/'native.py'),'preload'],check=True,capture_output=True,text=True,env=env)
print(result.stdout)
""",480)
        print('Pinned T4 worker staged. Run python -u overnight.py once the approval is granted.',flush=True)
    except BaseException:
        call('stop','-s',RUNTIME)
        raise


if __name__=='__main__':
    main()
