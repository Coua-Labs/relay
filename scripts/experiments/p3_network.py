"""Stage private Serve; raw device names, auth URLs and endpoints stay under private/."""
import argparse
import json
from pathlib import Path
import subprocess
import urllib.request

import p3_host as host


def run(args, timeout=25):
    try:
        r=subprocess.run(args,capture_output=True,text=True,timeout=timeout)
        return r.returncode,r.stdout,r.stderr
    except subprocess.TimeoutExpired as e:
        decode=lambda x:x.decode(errors='replace') if isinstance(x,bytes) else x or ''
        return 124,decode(e.stdout),decode(e.stderr)+'\ncommand timed out'


def stage(name):
    executable=Path('C:/Program Files/Tailscale/tailscale.exe')
    result={'scope':'host staging only; independent network not tested','installed':executable.exists(),
        'backend_state':None,'serve_configured':False,'host_https_authenticated':False,'worker_https_authenticated':False,
        'owner_action':'Run HOST_NETWORK_SETUP.cmd locally; finish installation/sign-in/HTTPS enablement.'}
    host.PRIVATE.mkdir(parents=True,exist_ok=True)
    def save():
        host.write(host.EVIDENCE/'tailscale-stage.json',result)
        print(json.dumps(result,indent=2))
    if not executable.exists():
        result['installer_observation']='winget downloaded Tailscale 1.104.5 and verified its hash; Windows installation has not completed'
        save();return 2
    code,out,err=run([str(executable),'version'])
    result['version']=out.splitlines()[0] if code==0 else 'unknown'
    code,out,err=run([str(executable),'status','--json'])
    (host.PRIVATE/'tailscale-status.json').write_text(out,encoding='utf-8')
    try: status=json.loads(out)
    except ValueError: status={}
    result['backend_state']=status.get('BackendState','unavailable')
    if result['backend_state']!='Running':
        result['owner_action']='Run HOST_NETWORK_SETUP.cmd and complete the local Tailscale sign-in.'
        save();return 2
    c=host.config(name)
    command=[str(executable),'serve','--bg','--https=443','--yes','http://127.0.0.1:'+str(c['port'])]
    code,out,err=run(command)
    (host.PRIVATE/'tailscale-serve.log').write_text(out+'\n'+err,encoding='utf-8')
    result['serve_exit_code']=code
    if code:
        result['owner_action']='Run HOST_NETWORK_SETUP.cmd locally to resolve the Serve HTTPS approval/timeout; enable HTTPS certificates if its local prompt requests it. Installation and sign-in are already complete.'
        if code==124:result['serve_timeout_seconds']=25
        if 'Serve is not enabled on your tailnet' in out:
            result['serve_disabled_on_tailnet']=True
            result['owner_action']='Run HOST_NETWORK_SETUP.cmd; approve Serve in the local browser it opens, then press Enter to retry HTTPS verification. Installation and sign-in are complete.'
        save();return 2
    code,out,err=run([str(executable),'serve','status','--json'])
    (host.PRIVATE/'tailscale-serve-status.json').write_text(out,encoding='utf-8')
    endpoint='https://'+status['Self']['DNSName'].rstrip('.')
    (host.PRIVATE/(name+'.endpoint')).write_text(endpoint,encoding='utf-8')
    result['serve_configured']=True
    token=json.loads((host.job(name)/'secrets.json').read_text())['host']
    request=urllib.request.Request(endpoint+'/manifest',headers={'Authorization':'Bearer '+token})
    try:
        with urllib.request.urlopen(request,timeout=25) as r:
            manifest=json.load(r)
        assert manifest['image']['id']==host.IMAGE['image_id']
        result['host_https_authenticated']=True
    except Exception as e:
        result['host_https_error_type']=type(e).__name__
    env=host.PRIVATE/(name+'-network.env')
    env.write_text('PILOT_URL='+endpoint+'\nPILOT_TOKEN='+token+'\n',encoding='utf-8')
    code="import os,json,urllib.request; r=urllib.request.Request(os.environ['PILOT_URL']+'/manifest',headers={'Authorization':'Bearer '+os.environ['PILOT_TOKEN']}); d=json.load(urllib.request.urlopen(r,timeout=20)); assert d['image']['id']=='"+host.IMAGE['image_id']+"'; print('authenticated HTTPS from verified worker image')"
    try:
        rc,out,err=run(['docker','run','--rm','--env-file',str(env),host.IMAGE['image_id'],'python','-c',code],timeout=45)
        (host.PRIVATE/'worker-https-probe.log').write_text(out+'\n'+err,encoding='utf-8')
        result['worker_https_exit_code']=rc
        result['worker_https_authenticated']=rc==0
    finally: env.unlink(missing_ok=True)
    if result['host_https_authenticated'] and result['worker_https_authenticated']:
        host.invites(name,endpoint)
        result['owner_action']='When the guest is available, share the host device with that trusted owner and restrict access to TCP 443; tell the implementation agent to begin P3.'
        save();return 0
    result['owner_action']='Fix Tailscale/Docker DNS and route to the private HTTPS service, then run HOST_NETWORK_SETUP.cmd again; do not bypass TLS.'
    save();return 2


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='adaptive-final');a=p.parse_args()
    raise SystemExit(stage(a.name))
