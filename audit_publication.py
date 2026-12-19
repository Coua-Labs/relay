"""Conservative publication gate. Reports paths/categories, never secret values."""
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/'evidence/adaptive/feature-publication-audit.json'

def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT)

def main():
    secrets=set()
    for p in (ROOT/'artifacts').rglob('secrets.json'):
        secrets.update(v.encode() for v in json.loads(p.read_text()).values() if isinstance(v,str) and len(v)>24)
    patterns={'live_invite':rb'se315:[A-Za-z0-9_=-]{80,}',
        'access_token':rb'(?:github_pat_|gh[pousr]_|hf_)[A-Za-z0-9_]{24,}',
        'private_key':rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
        'private_tailnet_endpoint':rb'https://[^\s"<>]+\.ts\.net',
        'tailnet_approval_link':rb'https://login\.tailscale\.com/[a-zA-Z]/[A-Za-z0-9_-]{8,}'}
    findings=[]
    def scan(path,blob):
        for category,pattern in patterns.items():
            if re.search(pattern,blob):findings.append({'path':path,'category':category})
        if any(secret in blob for secret in secrets):findings.append({'path':path,'category':'actual_local_job_secret'})
    candidates=git('ls-files','--cached','--others','--exclude-standard','-z').decode().split('\0')
    records=[]
    for name in sorted(set(candidates)-{''}):
        p=ROOT/name
        if p==OUTPUT or not p.is_file():continue
        blob=p.read_bytes();scan(name,blob)
        if p.suffix.lower() in {'.sqlite','.safetensors','.pt','.pth','.zip','.gz','.bin','.docx'}:
            findings.append({'path':name,'category':'large_or_private_artifact_class'})
        if p.suffix=='.json':
            try:
                d=json.loads(blob)
                # Published evidence must contain comparisons/metadata, not serialized training examples or tensors.
                if re.search(rb'"input_ids"\s*:',blob) or re.search(rb'"gradients"\s*:\s*"[A-Za-z0-9+/=]{100,}',blob):
                    findings.append({'path':name,'category':'raw_training_content'})
            except ValueError:findings.append({'path':name,'category':'invalid_json'})
        records.append({'path':name,'bytes':len(blob),'sha256':hashlib.sha256(blob).hexdigest()})
    objects=[]
    for line in git('rev-list','--objects','HEAD').decode().splitlines():
        oid,_,name=line.partition(' ');objects.append((oid,name))
    data=subprocess.check_output(['git','cat-file','--batch'],input=('\n'.join(o for o,_ in objects)+'\n').encode(),cwd=ROOT)
    offset=0;blobs=0
    for _,name in objects:
        end=data.index(b'\n',offset);header=data[offset:end].split();size=int(header[2]);offset=end+1
        blob=data[offset:offset+size];offset+=size+1
        if header[1]==b'blob':scan('history:'+name,blob);blobs+=1
    result={'pass':not findings,'head_audited':git('rev-parse','HEAD').decode().strip(),
        'history_commits':int(git('rev-list','--count','HEAD')),'reachable_history_blobs_scanned':blobs,
        'candidate_files':len(records),'candidate_bytes':sum(x['bytes'] for x in records),
        'local_secret_values_checked_without_disclosure':len(secrets),'findings':findings,
        'records':records,'excluded':'ignored private/, artifacts/, caches, archives, preload and dist; audit output itself'}
    OUTPUT.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='records'}))
    assert result['pass']

if __name__=='__main__':main()
