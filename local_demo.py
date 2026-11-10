"""Desktop replay: real GPU containers, independent caches, cold image miss + warm resume."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request


def run(cmd, log=None, capture=False):
    if log:
        with open(log,'w',encoding='utf-8') as f:
            return subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
    return subprocess.run(cmd,check=True,text=True,capture_output=capture)


def demo(a):
    root=Path(a.root).resolve(); evidence=Path('evidence').resolve()
    job_name=a.job_name
    job=root/'jobs'/job_name
    mounts=['--mount',f'type=bind,source={root},target=/large',
            '--mount',f'type=bind,source={Path.cwd()},target=/app,readonly',
            '--mount',f'type=bind,source={evidence},target=/evidence']
    create=['docker','run','--rm',*mounts,a.deps_image,'python','session.py','create',
        '--root','/large/jobs/'+job_name,'--artifacts','/large/qwen','--archive','/large/worker.tar.gz',
        '--image-id',a.image_id,'--workload','qwen','--steps','3']
    run(create,evidence/'create-qwen.log')
    private=Path('private');private.mkdir(exist_ok=True)
    tokens=json.loads((job/'secrets.json').read_text())
    for role,token in tokens.items():
        (private/f'{role}.token').write_text(token)
    name='se315-pilot-authority'
    url='http://127.0.0.1:8765'
    def serve():
        run(['docker','run','-d','--name',name,'-p','127.0.0.1:8765:8765',*mounts,a.deps_image,
            'python','session.py','resume','--root','/large/jobs/'+job_name],capture=True)
        deadline=time.monotonic()+90
        while time.monotonic()<deadline:
            try:
                req=urllib.request.Request(url+'/status',headers={'Authorization':'Bearer '+tokens['host']})
                with urllib.request.urlopen(req,timeout=2) as r:
                    json.load(r)
                return
            except Exception:
                time.sleep(.2)
        raise TimeoutError('authority did not become ready')
    def stop():
        run(['docker','stop',name],capture=True)
        run(['docker','rm',name],capture=True)
    def launcher(role,phase,only=False):
        cmd=[sys.executable,'launcher.py','join','--url',url,'--worker-url','http://host.docker.internal:8765',
            '--token-file',str(private/f'{role}.token'),'--cache',str(root/f'{role}-cache-qwen'),
            '--role',role,'--local-test','--log',str(evidence/f'{phase}-{role}-join.json'),
            '--container-name',f'se315-pilot-{role}']
        if only:
            cmd+=['--cache-only']
        return cmd
    serve()
    try:
        # Host prerequisite/cache setup is outside the guest invite interval.
        run(launcher('host','host-prerequisite',True),evidence/'host-prerequisite.log')
        info=json.loads(run(['docker','image','inspect',a.image_id],capture=True).stdout)[0]
        assert info['Config']['Labels']['org.opencontainers.image.title']=='se315-pilot-worker'
        assert (root/'worker.tar.gz').exists()
        run(['docker','image','rm','se315-pilot-worker:1'],evidence/'cold-remove-image.log')
        absent=subprocess.run(['docker','image','inspect',a.image_id],capture_output=True).returncode!=0
        assert absent, 'expected worker image must be absent for this cold-path exercise'
        for phase in ('cold','warm'):
            if phase=='warm':
                stop()
                manifest=json.loads((job/'manifest.json').read_text())
                manifest['training']['max_steps']=6
                (job/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
                serve()
            shutil.copyfile(job/'manifest.json',evidence/f'manifest-{phase}.json')
            streams=[]; processes=[]
            try:
                # Guest initiates both artifact and control connections.
                for role in ('guest','host'):
                    if role=='host' and phase=='cold':
                        deadline=time.monotonic()+600
                        while time.monotonic()<deadline:
                            loaded=subprocess.run(['docker','image','inspect',a.image_id],capture_output=True).returncode==0
                            if loaded:
                                break
                            if processes[0].poll() is not None:
                                raise RuntimeError('cold guest launcher failed; see cold-guest.log')
                            time.sleep(1)
                        assert loaded,'image load timeout'
                    stream=open(evidence/f'{phase}-{role}.log','w',encoding='utf-8');streams.append(stream)
                    processes.append(subprocess.Popen(launcher(role,phase),stdout=stream,stderr=subprocess.STDOUT))
                for child in processes:
                    code=child.wait(timeout=600)
                    assert code==0, f'launcher failed: {phase}; inspect logs'
            finally:
                for child in processes:
                    if child.poll() is None:
                        child.terminate();child.wait(timeout=10)
                for stream in streams:
                    stream.close()
            shutil.copyfile(job/'metrics.jsonl',evidence/f'{phase}-commits.jsonl')
            for role in ('host','guest'):
                shutil.copyfile(root/f'{role}-cache-qwen'/'worker.jsonl',evidence/f'{phase}-{role}-worker.jsonl')
            if phase=='warm':
                joined=json.loads((evidence/'warm-guest-join.json').read_text())
                assert all(v==0 for v in joined['content_bytes'].values()),joined['content_bytes']
        manifest=json.loads((job/'manifest.json').read_text())
        (evidence/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        (evidence/'local-demo-scope.json').write_text(json.dumps({'topology':'one-host two actual GPU containers on one RTX 5060 Ti',
            'cold_image_absent':absent,'docker_base_layers':'already cached by prerequisite image',
            'guest_cache':'separate from source and host cache', 'WAN':False},indent=2)+'\n')
        # Auth boundary checks use the real artifact service without storing endpoints or tokens.
        from urllib.error import HTTPError
        guards=[]
        for route,token,expected in [('/manifest','invalid',401),('/artifact/data/host.json',tokens['guest'],403),
                                     ('/artifact/data/validation.json',tokens['guest'],403),
                                     ('/artifact/../secrets.json',tokens['guest'],403)]:
            try:
                req=urllib.request.Request(url+route,headers={'Authorization':'Bearer '+token})
                urllib.request.urlopen(req)
                raise AssertionError('unexpected access '+route)
            except HTTPError as e:
                assert e.code==expected
                guards.append({'route':route,'expected':expected,'actual':e.code})
        (evidence/'artifact-auth-checks.json').write_text(json.dumps({'pass':True,'checks':guards},indent=2)+'\n')
        corrupt=root/'guest-cache-qwen/data/guest.json'
        content=corrupt.read_bytes()
        corrupt.write_bytes(b'corrupt cache bytes')
        run(launcher('guest','corrupt-repair',True),evidence/'corrupt-repair.log')
        assert corrupt.read_bytes()==content
    finally:
        stop()
    # Real workload trajectory check with the exact training image, after both workers have exited.
    run(['docker','run','--rm','--gpus','all',*mounts,a.image_id,'python','reference_job.py',
        '--job','/large/jobs/'+job_name,'--output','/evidence/qwen-trajectory.json'],evidence/'qwen-trajectory.log')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    p.add_argument('--image-id',required=True)
    p.add_argument('--deps-image',default='se315-pilot-deps:1')
    p.add_argument('--job-name',default='qwen-local-v1')
    a=p.parse_args();demo(a)
