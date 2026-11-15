"""Host-only auth/isolation check; no training or invite publication."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.request
import p3_host as host

def run(name):
    root=host.job(name);tokens=json.loads((root/'secrets.json').read_text())
    origin='http://127.0.0.1:'+str(host.config(name)['port'])
    def get(route,role=None):
        headers={'Authorization':'Bearer '+tokens[role]} if role else {}
        try:
            with urllib.request.urlopen(urllib.request.Request(origin+route,headers=headers),timeout=20) as r:return r.status,r.read()
        except urllib.error.HTTPError as e:return e.code,e.read()
    assert get('/manifest')[0]==401
    guest=json.loads(get('/manifest','guest')[1])
    assert not any(f['path'].startswith('data/') for f in guest['files'])
    assignments={r:json.loads(get('/assignment',r)[1]) for r in ('host','guest')}
    ids=[k for a in assignments.values() for k in a['examples']]
    assert len(ids)==len(set(ids))==guest['training']['global_batch']
    checks={}
    for route in ['/artifact/data/host.json','/artifact/data/guest.json','/artifact/data/validation.json','/'+assignments['host']['inputs'][0]['path']]:
        checks[route]=get(route,'guest')[0];assert checks[route]==403
    f=assignments['guest']['inputs'][0];code,blob=get('/'+f['path'],'guest')
    assert code==200 and len(blob)==f['bytes'] and hashlib.sha256(blob).hexdigest()==f['sha256']
    state=json.loads(get('/status','host')[1]);assert state['step']==0 and state['committed_steps']==[] and not state['pending']
    assert hashlib.sha256((root/'coordinator.py').read_bytes()).hexdigest()==guest['host_coordinator_module_sha256']
    host.write(host.EVIDENCE/'guest-manifest.json',guest)
    host.write(host.EVIDENCE/'staged-verification.json',{'pass':True,'scope':'host-only HTTP auth/isolation; not HTTPS/WAN',
        'unauthenticated_status':401,'guest_denials':checks,'assigned_object_bytes_verified':len(blob),
        'examples':{r:a['examples'] for r,a in assignments.items()},'weight_version':0,
        'committed_steps':[],'pending':[],'coordinator_snapshot_pinned':True,'image_id':guest['image']['id']})
    host.write(host.EVIDENCE/'staged-status.json',state)
    host.write(host.EVIDENCE/'manifest.json',json.loads((root/'manifest.json').read_text()))
    print('Staged state, snapshot, disjoint assignments and HTTP isolation PASS; no update committed.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='adaptive-final');run(p.parse_args().name)
