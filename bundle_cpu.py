"""Stage and clean up the bounded CPU-only delivery comparison."""
import json
from pathlib import Path
import subprocess
import time
from urllib.error import HTTPError

import overnight as run


OUT=Path('evidence/adaptive/input-bundle')
PRIVATE=Path('private/p3/input-bundle')
NAME='bundle-cpu'
RUNTIME='se315-bundle-cpu'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=Path('evidence/adaptive/batch2048/training-manifest.json')
    # Expanded-manifest hashing expects the frozen manifest in this experiment's evidence folder.
    (OUT/manifest.name).write_bytes(manifest.read_bytes())
    node=(PRIVATE/'cpu-node.txt').read_text().strip()
    run.OUT,run.PRIVATE,run.RUNTIME,run.NODE,run.PORT=OUT,PRIVATE,RUNTIME,node,8869
    run.G.update(OUT=OUT,PRIVATE=PRIVATE,GUEST=RUNTIME)
    run.host.EVIDENCE=OUT
    for _ in range(500):
        address=run.approved_ip()
        if address:
            break
        time.sleep(3)
    else:
        run.cli('stop','-s',RUNTIME)
        raise RuntimeError('Colab CPU approval was not observed within 25 minutes')
    (PRIVATE/'peer.txt').write_text(address)
    name=run.unused_name(NAME)
    try:
        run.fresh(name,2048,1,1628,'equal',expanded_manifest=run.read(manifest),allow_input_bundle=True)
        if run.network.stage(name):
            raise RuntimeError('Private HTTPS staging failed')
        plan=run.host.request(name,'/assignment')['plan_id']
        try:
            run.host.request(name,'/input-bundle/'+plan)
        except HTTPError as error:
            assert error.code==403
        else:
            raise AssertionError('host role unexpectedly retrieved a guest bundle')
        for file,target in ((PRIVATE/'peer.txt','peer.txt'),(Path('input_bundle.py'),'input_bundle.py'),
                (Path('evidence/adaptive/colab-one-step/se315_colab_link.py'),'se315_colab_link.py'),
                (Path('bundle_cpu_probe.py'),'bundle_cpu_probe.py'),
                (run.host.PRIVATE/(name+'-guest.invite'),'job.invite')):
            run.G['upload'](file,target)
        code=(b"import subprocess\n"
              b"p=subprocess.Popen(['python','-u','/content/se315/bundle_cpu_probe.py'],"
              b"stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)\n"
              b"for line in p.stdout: print(line,end='',flush=True)\n"
              b"if p.wait(): raise RuntimeError('CPU input verification failed')\n")
        subprocess.run([run.CLI,'exec','-s',RUNTIME,'--timeout','720'],input=code,check=True,timeout=760)
        run.G['colab']('download','/content/se315/bundle-cpu-result.json',str(OUT/'cpu-comparison.json'))
        proof=run.read(OUT/'cpu-comparison.json')
        final=run.host.request(name)
        assert final['step']==final['version']==0 and not final['pending'] and not final['committed_steps']
        proof.update(host_role_bundle_http=403,optimizer_commits=0,
                     speedup=proof['individual']['seconds']/proof['bundle']['seconds'])
        run.host.write(OUT/'cpu-comparison.json',proof)
    finally:
        if (run.host.job(name)/'host.json').is_file():
            run.G['stop_job'](name)
        run.cli('stop','-s',RUNTIME)
        run.host.EVIDENCE=PRIVATE
        restored=run.network.stage('adaptive-final')==0
        run.host.write(OUT/'cpu-cleanup.json',{'stopped':True,'original_endpoint_restored':restored})


if __name__=='__main__':
    main()
