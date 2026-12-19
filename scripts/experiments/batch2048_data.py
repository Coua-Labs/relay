"""Expand pinned training windows without changing the pilot or its holdout."""
import hashlib
import json
import os
from pathlib import Path
import shutil

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from prepare import digest, write
from scheduling import global_rows


OLD=Path('artifacts/qwen')
NEW=Path('artifacts/qwen-2048')
OUT=Path('evidence/adaptive/batch2048')
BATCH=2048


def main():
    source=json.loads((OLD/'source.json').read_bytes())
    paths=sorted((OLD/'source/wikitext-2-raw-v1').glob('train-*.parquet'))
    assert paths
    for path in paths:
        key=path.relative_to(OLD).as_posix()
        assert digest(path)==source['source_files'][key]['sha256']
    text='\n'.join(x for f in paths for x in pq.read_table(f)['text'].to_pylist())
    tok=AutoTokenizer.from_pretrained(OLD/'model',local_files_only=True)
    tokens=tok(text,add_special_tokens=False,verbose=False)['input_ids']
    assert len(tokens)==source['sizes']['train']['source_tokens']
    available,tail=divmod(len(tokens),128)
    batches=min(10,available//BATCH)
    assert batches>0
    rev=source['dataset_revision']
    rows=[]
    for i in range(batches*BATCH):
        t=tokens[i*128:(i+1)*128]
        rows.append({'id':f'{rev}:train:{i:06d}','tokens':t,'labels':t})
    pools={'host':rows[::2],'guest':rows[1::2]}
    (NEW/'data').mkdir(parents=True,exist_ok=True)
    for role,split in pools.items():
        old=json.loads((OLD/'data'/f'{role}.json').read_bytes())
        assert old==split[:len(old)]
        write(NEW/'data'/f'{role}.json',split)
    shutil.copyfile(OLD/'data/validation.json',NEW/'data/validation.json')
    template=json.loads(Path('evidence/adaptive/fullspeed/representative-manifest.json').read_bytes())
    for item in template['files']:
        rel=Path(item['path'])
        if rel.parts[0]=='model':
            dst=NEW/rel
            dst.parent.mkdir(parents=True,exist_ok=True)
            assert digest(OLD/rel)==item['sha256']
            if not dst.exists():
                os.link(OLD/rel,dst)
            assert digest(dst)==item['sha256']
    batches_ids=[[r['id'] for r in global_rows(pools,i,BATCH)] for i in range(batches)]
    assert len({key for batch in batches_ids for key in batch})==batches*BATCH
    validation_ids={r['id'] for r in json.loads((NEW/'data/validation.json').read_bytes())}
    assert not validation_ids.intersection(key for batch in batches_ids for key in batch)
    sequence_hashes=[hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()
                     for ids in batches_ids]
    source['preprocessing']='original train row order and tokenizer; contiguous nonoverlapping 128-token windows; even/odd pools; nine-or-fewer full disjoint batches; original validation bytes'
    source['sizes']['train'].update(available_windows=available,selected_windows=len(rows),
                                    unselected_full_windows=available-len(rows),discarded_tail_tokens=tail)
    source['batch_sequence']={'batch_size':BATCH,'full_distinct_batches':batches,
                              'ordered_id_sha256':sequence_hashes,'targets_per_batch':BATCH*127}
    write(NEW/'source.json',source)
    frozen={'source':source,'files':{p.relative_to(NEW).as_posix():{'sha256':digest(p),'bytes':p.stat().st_size}
                for p in [*sorted((NEW/'data').glob('*.json')),NEW/'source.json']},
            'original_validation_sha256':digest(OLD/'data/validation.json')}
    assert frozen['files']['data/validation.json']['sha256']==frozen['original_validation_sha256']
    OUT.mkdir(parents=True,exist_ok=True)
    write(OUT/'training-manifest.json',frozen)
    (OUT/'training-manifest.sha256').write_text(digest(OUT/'training-manifest.json')+'  training-manifest.json\n')
    print(json.dumps(source['batch_sequence']))


if __name__=='__main__':
    main()
