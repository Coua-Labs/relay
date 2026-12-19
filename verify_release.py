"""Check exact runtime source identities without exposing image environments or secrets."""
import hashlib
import json
from pathlib import Path
import subprocess
from prepare import digest

root=Path(__file__).resolve().parent
e=root/'evidence/adaptive'
release=json.loads((e/'image.json').read_text())
solo=json.loads((e/'solo-runtime.json').read_text())
files=['train.py','prepare.py','session.py','worker.py','checks.py','integration.py','benchmark.py',
    'reference_job.py','scheduling.py','adaptive.py','adaptive_worker.py','adaptive_checks.py','adaptive_experiments.py']

def inside(image,names):
    code='import json,hashlib;from pathlib import Path; print(json.dumps({n:hashlib.sha256(Path(n).read_bytes()).hexdigest() for n in '+repr(names)+'}))'
    return json.loads(subprocess.check_output(['docker','run','--rm',image,'python','-c',code],text=True))

current=inside(release['image_id'],files)
local={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in files}
overlays=[]
assert all(current[n]==local[n] for n in files if n not in overlays)
old=inside(solo['image_id'],['train.py','benchmark.py'])
assert old=={n:current[n] for n in old}
baseline=json.loads((root/'evidence/image.json').read_text())
assert digest(root/'artifacts/worker.tar.gz')==baseline['archive_sha256']
value={'pass':True,'release_image':release['image_id'],'worker_sources_match_working_tree':True,'source_sha256':current,
    'host_coordinator_overlay_sha256':{n:local[n] for n in overlays},
    'overlay_note':'Final runtime contains corrected telemetry and queue attribution. Host pins an identical coordinator source snapshot for stable resume.',
    'batch32_runtime_image':solo['image_id'],'batch32_numerical_and_benchmark_sources_identical_to_release':old,
    'baseline_archive_sha256_verified':baseline['archive_sha256'],'baseline_image':baseline['image_id']}
(e/'release-verification.json').write_text(json.dumps(value,indent=2)+'\n')
print('Release source hashes, earlier solo32 kernels and preserved baseline archive PASS')
