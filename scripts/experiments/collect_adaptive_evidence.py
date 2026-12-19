"""Retain full local records; publish timings/IDs without repeated cache inventories."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parent
E=ROOT/'evidence/adaptive'
RAW=ROOT/'artifacts/adaptive-final-raw-evidence'

def scrub(value):
    if isinstance(value,list):return [scrub(x) for x in value]
    if not isinstance(value,dict):return value
    value={k:scrub(v) for k,v in value.items()}
    if 'cached_ids' in value:
        ids=value.pop('cached_ids')
        value['cached_id_count']=len(ids)
        value['cached_ids_sha256']=hashlib.sha256(json.dumps(ids,sort_keys=True).encode()).hexdigest()
    return value

if __name__=='__main__':
    mappings={'cpu-final-runtime':'adaptive-cpu-final-runtime','qwen32-final-runtime':'adaptive-qwen32-final-runtime'}
    inventory=[]
    for folder,run in mappings.items():
        for p in (E/folder).glob('b*.json'):
            retained=RAW/folder/p.name;retained.parent.mkdir(parents=True,exist_ok=True)
            if not retained.exists():shutil.copyfile(p,retained)
            d=json.loads(retained.read_text());base=ROOT/'artifacts'/run/p.stem
            totals={}
            logdir=E/folder/'workers';logdir.mkdir(exist_ok=True)
            for role in ['host','guest']:
                source=base/(role+'.jsonl')
                target=logdir/(p.stem+'-'+role+'.jsonl')
                lines=[scrub(json.loads(x)) for x in source.read_text().splitlines()]
                target.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in lines))
                for line in (base/(role+'.log')).read_text().splitlines():
                    try:item=json.loads(line)
                    except ValueError:continue
                    if item.get('done') and 'traffic' in item:totals[role]=item
            d=scrub(d);d['measured_worker_totals']=totals
            p.write_text(json.dumps(d,indent=2)+'\n')
            inventory.append({'file':str(p.relative_to(E)),'full_record_sha256':hashlib.sha256(retained.read_bytes()).hexdigest(),
                'retained_local_path':str(retained.relative_to(ROOT)),'published_bytes':p.stat().st_size})
    (E/'evidence-inventory.json').write_text(json.dumps({'sanitization':'repeated cached ID arrays replaced by count and SHA256; no timing/sample/plan/tensor-comparison fields removed',
        'records':inventory},indent=2)+'\n')
    print(json.dumps({'collected':len(inventory),'published_case_bytes':sum(x['published_bytes'] for x in inventory)}))
