"""Export once, gzip streaming to the roomy artifact disk, and identify both objects."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import time
from prepare import digest

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--image',default='se315-pilot-worker:1')
    p.add_argument('--output',required=True)
    p.add_argument('--record',default='evidence/image.json')
    a=p.parse_args()
    output=Path(a.output)
    if output.exists():
        raise FileExistsError('archive already exported; refusing to overwrite')
    info=json.loads(subprocess.check_output(['docker','image','inspect',a.image]))[0]
    start=time.perf_counter()
    process=subprocess.Popen(['docker','image','save',info['Id']],stdout=subprocess.PIPE)
    with gzip.open(str(output)+'.tmp','wb',compresslevel=1) as f:
        shutil.copyfileobj(process.stdout,f,length=4*1024*1024)
    if process.wait():
        raise RuntimeError('docker save failed')
    Path(str(output)+'.tmp').replace(output)
    record={'image_id':info['Id'],'platform':info['Os']+'/'+info['Architecture'],
        'uncompressed_image_size_bytes':info['Size'],'archive_sha256':digest(output),
        'archive_bytes':output.stat().st_size,'export_seconds':time.perf_counter()-start,
        'archive_path':str(output),'gzip_level':1}
    Path(a.record).write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record))
