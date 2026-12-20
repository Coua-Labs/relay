"""Host-only stdlib control plane; reuses the verified image and frozen assets."""
import argparse
import base64
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import time
import urllib.request
from uuid import uuid4
import zipfile

from model_profiles import GENERIC_CAUSAL, MODELS, QWEN, model_identity

ROOT = Path(__file__).resolve().parent
TUNING_FILES = ("worker.py", "adaptive_worker.py", "worker_tuning.py", "train.py", "model_profiles.py",
                "pytorch_workload.py", "torch_recipe.py")


def worker_program():
    return hashlib.sha256("".join(sha(ROOT / name) for name in TUNING_FILES).encode()).hexdigest()
ARTIFACTS = ROOT / 'artifacts'
PRIVATE = ROOT / 'private' / 'p3'
EVIDENCE = ROOT / 'evidence' / 'p3'
RUNTIME_RECORD=ROOT/'evidence/adaptive/image.json'
if not RUNTIME_RECORD.exists():RUNTIME_RECORD=ROOT/'evidence/image.json'
if RUNTIME_RECORD.parent.name=='adaptive':EVIDENCE=ROOT/'evidence/adaptive'
IMAGE = json.loads(RUNTIME_RECORD.read_text())
BASELINE = json.loads((ROOT / 'evidence/manifest.json').read_text())
DOCKER = ['docker']
JOB_ROOT = None


def shared_release():
    path = ROOT / 'worker-release.json'
    return json.loads(path.read_bytes()) if path.is_file() else None


def local_release(image):
    path = ROOT / "runtime-spec.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_bytes())
    if value.get("image_id") != image or not image:
        return None
    return {"image_id": image, "modules": value["modules"], "runtime_spec": sha(path)}


def job_mounts():
    mounts = ['--mount', f'type=bind,source={ARTIFACTS},target=/large']
    if JOB_ROOT is not None:
        mounts += ['--mount', f'type=bind,source={JOB_ROOT},target=/large/jobs']
    return mounts


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')


def docker(*args):
    result = subprocess.run([*DOCKER, *args], capture_output=True, text=True)
    if result.returncode:
        detail = result.stderr.strip().splitlines()
        raise RuntimeError('Docker could not prepare or start the coordinator. ' +
                           (detail[-1][:300] if detail else f'Command exited {result.returncode}. Retry with the local Docker engine running.'))
    return result.stdout


def job(name):
    if not re.fullmatch('[a-z0-9][a-z0-9-]{0,39}', name):
        raise ValueError('name must be 1-40 lowercase letters/digits/hyphens')
    return (JOB_ROOT or ARTIFACTS / 'jobs') / ('p3-'+name)


def config(name):
    return json.loads((job(name)/'host.json').read_text())


def container_owner():
    return ['--user', f'{os.getuid()}:{os.getgid()}', '-e', 'HOME=/tmp'] if os.name != 'nt' else []


def request(name, route='/status'):
    c = config(name)
    token = json.loads((job(name)/'secrets.json').read_text())['host']
    req = urllib.request.Request('http://127.0.0.1:'+str(c['port'])+route,
                                  headers={'Authorization':'Bearer '+token})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.load(r)


def invites(name, endpoint, local=False):
    if not (endpoint.startswith('https://') or local and endpoint.startswith('http://127.0.0.1:')):
        raise ValueError('invite needs a private HTTPS origin (or explicit local rehearsal)')
    manifest = json.loads((job(name)/'manifest.json').read_text())
    secrets = json.loads((job(name)/'secrets.json').read_text())
    PRIVATE.mkdir(parents=True, exist_ok=True)
    for role, token in secrets.items():
        payload = {'url':endpoint.rstrip('/'), 'token':token, 'role':role,
                   'job':manifest['job'], 'image_id':manifest['image']['id']}
        encoded = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip('=')
        (PRIVATE/(name+'-'+role+'.invite')).write_text('se315:'+encoded, encoding='utf-8')
    print('Private host/guest invites written under private/p3; not printed or included in evidence.')


def model_root(project):
    if not project:
        return ARTIFACTS / MODELS[QWEN]["folder"]
    source = json.loads((project / "source.json").read_bytes())
    if "model_content_sha256" in source:
        return project
    return ARTIFACTS / MODELS[source["model"]]["folder"]


def model_files(project):
    root = model_root(project) / "model"
    if project and root.parent == project:
        source = json.loads((project / "source.json").read_bytes())
        files = json.loads((project / "model-files.json").read_bytes())
        if model_identity(files) != source["model_content_sha256"]:
            raise ValueError("The staged model file manifest differs from its content identity.")
        present = {item.name for item in root.iterdir() if item.is_file()}
        if present != files.keys():
            raise ValueError("The staged model contains unexpected or missing files.")
        return {f"model/{name}": tuple(values) for name, values in files.items()}
    if root.parent.name == MODELS[QWEN]["folder"]:
        return {item["path"]: (item["bytes"], item["sha256"]) for item in BASELINE["files"]
                if item["path"].startswith("model/")}
    profile = next(profile for profile in MODELS.values() if profile["folder"] == root.parent.name)
    allowed = profile["files"] | profile.get("tokenizer_files", {})
    if not root.is_dir():
        raise ValueError("The selected pinned model directory is missing.")
    present = {path.name: path for path in root.iterdir() if path.is_file()}
    if not profile["files"].keys() <= present.keys() <= allowed.keys():
        raise ValueError("The selected model directory must contain only its verified model and tokenizer files.")
    return {f"model/{name}": (path.stat().st_size, allowed[name]) for name, path in present.items()}


def project_security(training, image):
    package = training.get("custom_project_sha256")
    if not package:
        return []
    approval = f"{package}@{image}"
    if (not re.fullmatch(r"[a-f0-9]{64}@sha256:[a-f0-9]{64}", approval)
            or approval not in os.environ.get("SE315_APPROVED_WORKLOADS", "").split(",")):
        raise ValueError("Approve the exact custom project SHA-256 and worker image on this device before training.")
    return ["--env", "SE315_APPROVED_WORKLOADS=" + approval,
            "--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only", "--tmpfs", "/tmp"]


def project_mounts(project):
    mounts = ['--mount', f'type=bind,source={project},target=/submitted,readonly']
    root = model_root(project)
    if root != project:
        mounts.extend(['--mount', f'type=bind,source={root / "model"},target=/submitted/model,readonly'])
    return mounts


def create(name, port, steps, local, policy='equal',batch=8,prefetch='off',workers='host,guest',delivery=None,
           pairing_host=None, project=None, execution=None, worker_optimization=None, provisioned_image=None):
    target = job(name)
    if target.exists():
        raise FileExistsError('job already exists; choose a new name or use status/resume')
    provisioned = local_release(provisioned_image) if provisioned_image else None
    if provisioned_image and (not provisioned or not project):
        raise ValueError("The provisioned runtime must match this launcher's build specification.")
    release = provisioned or (shared_release() if delivery else None)
    if delivery and (not release or workers != 'host,guest' and not (project or execution)):
        raise ValueError('Shared input delivery requires the packaged two-worker runtime.')
    image_id = release['image_id'] if release else IMAGE['image_id']
    actual = json.loads(docker('image','inspect', image_id))[0]
    assert actual['Id'] == image_id and actual['Os']+'/'+actual['Architecture']=='linux/amd64'
    archive = Path(IMAGE['archive_path'])
    loaded_archive = not archive.is_file() and bool(project) and workers == "host"
    if not (loaded_archive or provisioned):
        assert archive.stat().st_size == IMAGE['archive_bytes'], 'archive differs; restore verified export'
    assets = model_root(project)
    expected = model_files(project) if project else {item["path"]: (item["bytes"], item["sha256"])
                                                     for item in BASELINE["files"]}
    for relative, (size, digest) in expected.items():
        path = assets / relative
        assert path.stat().st_size == size and sha(path) == digest, 'asset differs: ' + relative
    staged = target.with_name(target.name + '-prepare-' + uuid4().hex[:8]) if project else target
    relative = '/large/jobs/'+staged.name
    extras = project_mounts(project) if project else []
    if project or execution:
        for module in ('session.py', 'train.py', 'model_profiles.py', 'pytorch_workload.py', 'torch_recipe.py'):
            extras.extend(['--mount', f'type=bind,source={ROOT / module},target=/app/{module},readonly'])
    offline = ['--network', 'none'] if project else []
    command = ['run', '--rm', *offline, *container_owner(), *job_mounts(), *extras, image_id,
        'python','session.py','create','--root',relative,'--artifacts','/submitted' if project else '/large/qwen',
        '--archive','/large/'+archive.name,'--image-id',image_id,'--workload','qwen','--steps',str(steps),
        '--policy',policy,'--global-batch',str(batch),'--prefetch',prefetch,'--workers',workers]
    if release:
        command.extend(['--input-delivery', delivery])
        if policy == 'adaptive':
            command.append('--robust-scheduler')
    if project:
        recipe = json.loads((project / 'recipe.json').read_bytes())
        command[2:2] = project_security(recipe, image_id)
        contract = recipe.get('workload_contract', 'causal-lora-v1')
        if contract == GENERIC_CAUSAL and recipe['batch'] < len(workers.split(',')):
            raise ValueError('Use a batch at least as large as the enrolled worker count, or choose solo mode.')
        command.extend(['--submitted', '/submitted/recipe.json', '--worker-program', worker_program(),
                        '--workload-contract', contract])
        if worker_optimization:
            command.extend(['--worker-optimization', worker_optimization])
    if provisioned:
        command.extend(["--runtime-spec", provisioned["runtime_spec"]])
    elif loaded_archive:
        command.extend(['--loaded-archive-bytes', str(IMAGE['archive_bytes']),
                        '--loaded-archive-sha256', IMAGE['archive_sha256']])
    if execution:
        command.extend(['--execution-selection', execution, '--elastic'])
    started = time.perf_counter()
    try:
        output = docker(*command)
        new = json.loads((staged/'manifest.json').read_text())
        assert provisioned or new['image']['archive_sha256'] == IMAGE['archive_sha256'], 'archive differs; restore verified export'
        signature=lambda files:{(f['path'],f['sha256'],f['bytes'],f['kind']) for f in files}
        if project:
            assert {item["path"]: (item["bytes"], item["sha256"]) for item in new["files"]} == expected
        else:
            assert {k:new['training'][k] for k in BASELINE['training'] if k not in ('max_steps','global_batch')} == {k:v for k,v in BASELINE['training'].items() if k not in ('max_steps','global_batch')}
            assert signature(new['files'])==signature(BASELINE['files']) and new['source']==BASELINE['source']
        if release:
            if not provisioned:
                new['image'].update(archive_kind='verified-base', base_id=release['base_id'],
                                    release_sha256=release['delta_sha256'])
            new['host_coordinator_module_sha256']=release['modules']['session.py']
        else:
            new['host_coordinator_module_sha256']=sha(ROOT/'session.py')
            shutil.copyfile(ROOT/'session.py',staged/'coordinator.py')
        if pairing_host is not None:
            assert release and not local
            shutil.copyfile(ROOT/'session.py', staged/'coordinator.py')
            shutil.copyfile(ROOT/'pairing.py', staged/'pairing.py')
            new['host_coordinator_module_sha256']=sha(staged/'coordinator.py')
            new['host_pairing_module_sha256']=sha(staged/'pairing.py')
            write(staged/'pairing-host.json', {'host': pairing_host})
        elif project or execution:
            shutil.copyfile(ROOT/'session.py', staged/'coordinator.py')
            new['host_coordinator_module_sha256']=sha(staged/'coordinator.py')
        if (staged / 'coordinator.py').is_file():
            shutil.copyfile(ROOT / 'train.py', staged / 'train.py')
            new['host_workload_module_sha256'] = sha(staged / 'train.py')
        if execution or project:
            new['execution_modules'] = {}
            modules = ('adaptive.py', 'scheduling.py')
            if execution:
                modules += ('execution.py', 'elastic.py')
            contract = new['training'].get('workload_contract')
            if contract in (GENERIC_CAUSAL, 'torch-supervised-v1'):
                modules += ('model_profiles.py',)
            if contract == 'torch-supervised-v1':
                modules += ('pytorch_workload.py', 'torch_recipe.py')
            for module in modules:
                shutil.copyfile(ROOT / module, staged / module)
                new['execution_modules'][module] = sha(staged / module)
        write(staged/'manifest.json',new)
        container = 'se315-p3-authority-' + name
        if project:
            container += '-' + new['job'][:8]
        write(staged/'host.json', {'name':name,'port':port,'container':container,
            'image_id':image_id,'coordinator_module_sha256':new['host_coordinator_module_sha256'],
            **({'project': str(project)} if project else {})})
        if project:
            staged.rename(target)
    finally:
        if project and staged.is_dir() and staged.resolve().parent == target.parent.resolve():
            shutil.rmtree(staged)
    write(EVIDENCE/(name+'-create.json'), {'pass':True,'command':['docker',*command],
        'seconds':time.perf_counter()-started,'result':json.loads(output.splitlines()[-1]),
        'image_id':actual['Id'],'archive_sha256':new['image'].get('archive_sha256'),
        'training':new['training'],'files_equal_pilot':not project,'source_equal_pilot':not project,
        'coordinator_module_sha256':new['host_coordinator_module_sha256']})
    start(name)
    if local:
        invites(name,'http://127.0.0.1:'+str(port),True)
    print('Created bounded job; no GPU worker was started.')


def owns_job_mount(container):
    source, target = (JOB_ROOT, "/large/jobs") if JOB_ROOT is not None else (ARTIFACTS, "/large")
    return any(mount["Destination"] == target and mount["Type"] == "bind"
               and Path(mount["Source"]).resolve() == source.resolve() for mount in container["Mounts"])


def use_rollback_journal(checkpoint):
    # Let SQLite fold committed WAL pages into the database while the authority is stopped.
    with closing(sqlite3.connect(checkpoint.resolve().as_uri() + "?mode=rw", uri=True, timeout=8)) as db:
        if db.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
            raise RuntimeError("Could not reopen the Windows checkpoint. Close other readers and resume again.")


def workload_module(name, manifest):
    pin = manifest.get('host_workload_module_sha256')
    if not pin:
        return ROOT / 'train.py'
    snapshot = job(name) / 'train.py'
    if sha(snapshot) != pin:
        raise ValueError('Workload implementation differs from this job checkpoint.')
    return snapshot


def start(name):
    c = config(name)
    manifest=json.loads((job(name)/'manifest.json').read_text())
    provisioned = local_release(c["image_id"])
    if provisioned and manifest["image"].get("runtime_spec_sha256") != provisioned["runtime_spec"]:
        raise ValueError("The retained job requires its original runtime specification.")
    release = provisioned or shared_release()
    mount = []
    if release and c['image_id'] == release['image_id']:
        module_hash = release['modules']['session.py']
        if manifest.get('host_pairing_module_sha256'):
            coordinator = job(name)/'coordinator.py'
            pairing = job(name)/'pairing.py'
            module_hash = sha(coordinator)
            if not (job(name)/'pairing-host.json').is_file() or sha(pairing) != manifest['host_pairing_module_sha256']:
                raise ValueError('pairing coordinator files differ from the pinned job')
            mount = ['--mount', f'type=bind,source={coordinator},target=/app/session.py,readonly',
                     '--mount', f'type=bind,source={pairing},target=/app/pairing.py,readonly']
        elif c.get('project') or manifest.get('execution_modules'):
            coordinator = job(name)/'coordinator.py'
            module_hash = sha(coordinator)
            mount = ['--mount', f'type=bind,source={coordinator},target=/app/session.py,readonly']
        if c.get('project'):
            mount.extend(project_mounts(Path(c['project'])))
        modules = manifest.get('execution_modules')
        if modules:
            expected = {'adaptive.py', 'scheduling.py'}
            if manifest['training'].get('execution_selection'):
                expected.add('execution.py')
            if manifest['training'].get('elastic'):
                expected.add('elastic.py')
            contract = manifest['training'].get('workload_contract')
            if contract in (GENERIC_CAUSAL, 'torch-supervised-v1'):
                expected.add('model_profiles.py')
            if contract == 'torch-supervised-v1':
                expected.update(('pytorch_workload.py', 'torch_recipe.py'))
            if set(modules) != expected:
                raise ValueError('Unexpected execution coordinator modules.')
            for module, digest in modules.items():
                snapshot = job(name) / module
                if sha(snapshot) != digest:
                    raise ValueError('Execution coordinator differs from this job checkpoint.')
                mount.extend(['--mount', f'type=bind,source={snapshot},target=/app/{module},readonly'])
    elif c['image_id'] == IMAGE['image_id']:
        module=job(name)/'coordinator.py' if manifest.get('host_coordinator_module_sha256') else ROOT/'session.py'
        module_hash=sha(module)
        mount=['--mount',f'type=bind,source={module},target=/app/session.py,readonly']
    else:
        raise ValueError('job belongs to another release; install its matching Relay launcher before resuming')
    if manifest.get('host_workload_module_sha256'):
        snapshot = workload_module(name, manifest)
        mount.extend(['--mount', f'type=bind,source={snapshot},target=/app/train.py,readonly'])
    if manifest['image']['id'] != c['image_id'] or manifest.get('host_coordinator_module_sha256') not in (None,module_hash):
        raise ValueError('coordinator runtime differs from this job manifest; restore its pinned release before resume')
    c['coordinator_module_sha256']=module_hash
    write(job(name)/'host.json',c)
    existing=subprocess.run([*DOCKER,'inspect',c['container']],capture_output=True,text=True)
    windows = os.name == "nt"
    checkpoint = job(name) / "state.sqlite"
    if existing.returncode==0:
        container=json.loads(existing.stdout)[0]
        assert container['Image']==c['image_id'] and container['Config']['Labels'].get('se315.p3.host')=='true', 'container name belongs to another service'
        if '/large/jobs/'+job(name).name not in container['Config']['Cmd'] or not owns_job_mount(container):
            raise RuntimeError("Docker could not start the coordinator. This container belongs to a different job folder.")
        if not container['State']['Running']:
            if windows:
                use_rollback_journal(checkpoint)
            docker('start',c['container'])
    else:
        if windows:
            use_rollback_journal(checkpoint)
        journal = ["--env", "SE315_ROLLBACK_JOURNAL=1"] if windows else []
        docker('run','-d','--name',c['container'],'--label','se315.p3.host=true', *container_owner(), *journal,
            '-p','127.0.0.1:'+str(c['port'])+':8765',
            *job_mounts(), *mount, *project_security(manifest['training'], c['image_id']),
            c['image_id'],'python','session.py','resume','--root','/large/jobs/'+job(name).name,'--launcher-events')
    deadline=time.monotonic()+60
    while time.monotonic()<deadline:
        try:
            request(name)
            print('CPU authority listening on host loopback port '+str(c['port']))
            return
        except Exception:
            time.sleep(.2)
    raise TimeoutError('authority startup; inspect its local container logs')


def preload(output):
    output=Path(output).resolve()
    files=[x for x in BASELINE['files'] if 'guest' in x['roles'] and (RUNTIME_RECORD.name!='image.json' or RUNTIME_RECORD.parent.name!='adaptive' or not x['path'].startswith('data/'))]
    for item in files+[{'path':'worker.tar.gz','bytes':IMAGE['archive_bytes'],'sha256':IMAGE['archive_sha256']}]:
        source=ARTIFACTS/'qwen'/item['path'] if item['path']!='worker.tar.gz' else Path(IMAGE['archive_path'])
        dest=output/item['path']; dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            assert dest.stat().st_size==item['bytes'] and sha(dest)==item['sha256'], 'preload target differs; use a fresh directory'
        else:
            shutil.copyfile(source,dest)
    public={'image':{'id':IMAGE['image_id'],'archive_sha256':IMAGE['archive_sha256'],'archive_bytes':IMAGE['archive_bytes']},
        'files':files,'source':BASELINE['source'],'authority':'content inventory only; train only a committed authenticated assignment'}
    write(output/'manifest.public.json',public)
    assert not (output/'data/host.json').exists() and not (output/'data/validation.json').exists()
    write(EVIDENCE/'preload.json',{'path':str(output),'static_bytes_excluding_metadata':IMAGE['archive_bytes']+sum(f['bytes'] for f in files if f['kind']!='metadata'),
        'metadata_bytes':sum(f['bytes'] for f in files if f['kind']=='metadata'),'no_training_shards':not any(f['path'].startswith('data/') for f in files),'archive_reused_not_reexported':True})
    print('Guest-only verified preload folder ready; copy it by USB/LAN beside the launcher as preload/.')


def bundle():
    output=ROOT/'dist/relay-friend.zip';output.parent.mkdir(exist_ok=True)
    names=['Join.cmd','Stop.cmd','Join-Relay.ps1','FRIEND_README.md']
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.write(ROOT/name,name)
    write(EVIDENCE/'friend-bundle.json',{'path':output.relative_to(ROOT).as_posix(),'bytes':output.stat().st_size,'sha256':sha(output),
        'files':{name:sha(ROOT/name) for name in names},'contains_invite':False})
    print('Created dist/relay-friend.zip; send its checksum through your trusted channel.')


if __name__=='__main__':
    import train_on_pc

    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='command',required=True)
    solo=sub.add_parser('train',help='Train on this PC with one local GPU worker')
    train_on_pc.add_arguments(solo)
    c=sub.add_parser('create');c.add_argument('--name',required=True);c.add_argument('--port',type=int,default=8765);c.add_argument('--steps',type=int,default=6);c.add_argument('--local-test',action='store_true')
    c.add_argument('--policy',choices=['equal','adaptive'],default='equal');c.add_argument('--global-batch',type=int,choices=[8,32,64],default=8);c.add_argument('--prefetch',choices=['off','on'],default='off');c.add_argument('--workers',default='host,guest')
    for cmd in ('resume','status','stop','invite'):
        x=sub.add_parser(cmd);x.add_argument('--name',required=True)
        if cmd=='invite': x.add_argument('--endpoint-file',type=Path,required=True)
    x=sub.add_parser('preload');x.add_argument('--output',type=Path,default=ARTIFACTS/'adaptive-final-preload')
    sub.add_parser('bundle')
    a=p.parse_args()
    if a.command=='train':train_on_pc.run(a,solo)
    elif a.command=='create':create(a.name,a.port,a.steps,a.local_test,a.policy,a.global_batch,a.prefetch,a.workers)
    elif a.command=='resume':start(a.name)
    elif a.command=='status':print(json.dumps(request(a.name),indent=2))
    elif a.command=='stop':
        docker('stop',config(a.name)['container']);docker('rm',config(a.name)['container']);print('CPU authority stopped; job state retained.')
    elif a.command=='invite':invites(a.name,a.endpoint_file.read_text().strip())
    elif a.command=='preload':preload(a.output)
    elif a.command=='bundle':bundle()
