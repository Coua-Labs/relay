"""Run the released guest worker through the coordinator-only Tailscale transport."""

import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.error

from prepare import digest
import se315_colab_link as link


ROOT = link.ROOT
CACHE = ROOT / 'cache'


def read(path):
    return json.loads(path.read_bytes())


def preload():
    from huggingface_hub import hf_hub_download

    manifest = read(ROOT / 'static.json')
    source = manifest['source']
    for item in manifest['files']:
        rel = Path(item['path'])
        if rel.parts[0] == 'model':
            local = Path(hf_hub_download(source['model'], rel.name, revision=source['model_revision'],
                                         local_dir=CACHE / 'model'))
        elif rel == Path('source.json'):
            local = CACHE / rel
        else:
            raise ValueError('unexpected static guest file')
        assert local.stat().st_size == item['bytes'] and digest(local) == item['sha256']
    print(json.dumps({'verified_static_files': len(manifest['files']),
                      'static_bytes': sum(f['bytes'] for f in manifest['files'])}), flush=True)


def run(name):
    import torch
    import worker

    assert torch.cuda.is_available() and torch.__version__ == '2.7.1+cu128'
    state = subprocess.check_output(link.tailscale('status', '--json'), text=True, timeout=10)
    assert json.loads(state)['BackendState'] == 'Running', 'temporary node still needs approval'
    encoded = (ROOT / 'job.invite').read_text().strip().removeprefix('se315:')
    invite = json.loads(base64.urlsafe_b64decode(encoded + '=' * (-len(encoded) % 4)))
    assert invite['role'] == 'guest'
    origin, token = invite['url'], invite['token']
    link.install_coordinator_transport(origin, (ROOT / 'peer.txt').read_text().strip())
    try:
        worker.request(origin, '/manifest', 'invalid-preflight-token')
    except urllib.error.HTTPError as error:
        if error.code != 401:
            raise
    else:
        raise RuntimeError('unauthenticated request was accepted')
    manifest, _, _ = worker.request(origin, '/manifest', token)
    assert manifest['job'] == invite['job'] and manifest['image']['id'] == invite['image_id']
    cfg = manifest['training']
    expected = read(ROOT / 'expected.json')
    assert manifest['schema'] == 2 and cfg == expected and 'guest' in cfg['workers']
    assert cfg['precision'] == 'fp32' and cfg['microbatch'] == 1 and not cfg['prefetch']
    assert cfg['optimizer'] == 'adamw' and cfg['lr'] == 1e-4 and cfg['weight_decay'] == 0
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                   '--format=csv,noheader'], text=True).strip()
    print(json.dumps({'run': name, 'authenticated': True, 'invalid_auth_status': 401, 'gpu': gpu,
                      'torch': str(torch.__version__), 'cuda': torch.version.cuda}), flush=True)
    if name == 'probe':
        status, _, _ = worker.request(origin, '/status', token)
        assert status['step'] == status['version'] == 0 and not status['pending']
        print(json.dumps({'step': 0, 'version': 0, 'pending': [], 'worker_request': 'worker.request'}), flush=True)
        return
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    worker.run(origin, str(CACHE), 'guest', token, 'cuda', str(ROOT / (name + '.jsonl')))


if __name__ == '__main__':
    if sys.argv[1] == 'preload':
        preload()
    else:
        run(sys.argv[1])
