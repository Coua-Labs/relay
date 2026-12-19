"""Benchmark one eligible assignment over the private Colab HTTP transport."""
import base64
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from urllib.error import HTTPError

from input_bundle import fetch, get, validate
import se315_colab_link as link


def main():
    root=Path('/content/se315')
    invitation=(root/'job.invite').read_text().strip().removeprefix('se315:')
    invite=json.loads(base64.urlsafe_b64decode(invitation+'='*(-len(invitation)%4)))
    assert invite['role']=='guest'
    url,token=invite['url'],invite['token']
    link.install_coordinator_transport(url,(root/'peer.txt').read_text().strip())
    assignment=json.loads(get(url,token,'assignment',8*1024*1024))
    inputs=assignment['inputs']
    assert not assignment['provisional'] and assignment['step']==assignment['version']==0
    assert len(inputs)==420 and [r['id'] for r in inputs]==assignment['examples']
    route='input-bundle/'+assignment['plan_id']
    for secret,path,code in (('invalid',route,401),(token,'input-bundle/'+'0'*64,403)):
        try:
            get(url,secret,path,2_000_000)
        except HTTPError as error:
            assert error.code==code
        else:
            raise AssertionError('authorization check unexpectedly succeeded')

    start=perf_counter()
    bundled,wire_bytes=fetch(url,token,assignment)
    bundle_elapsed=perf_counter()-start
    start=perf_counter()
    individual=[]
    for i,item in enumerate(inputs,1):
        body=get(url,token,item['path'],item['bytes'])
        validate(item,body)
        individual.append(body)
        if i%60==0:
            print(f'Individual input requests verified: {i}/{len(inputs)}',flush=True)
    individual_elapsed=perf_counter()-start
    assert bundled==individual
    try:
        validate(inputs[0],individual[0][:-1]+b' ')
    except ValueError:
        pass
    else:
        raise AssertionError('tampered body passed validation')
    result={'runtime':'Colab CPU','examples':len(inputs),'order':['bundle','individual'],
            'assignment_examples_sha256':hashlib.sha256(json.dumps(assignment['examples']).encode()).hexdigest(),
            'individual':{'requests':len(inputs),'body_bytes':sum(map(len,individual)),'seconds':individual_elapsed},
            'bundle':{'requests':1,'body_bytes':wire_bytes,'seconds':bundle_elapsed},
            'identical_verified_objects':True,'invalid_credentials_http':401,
            'unknown_plan_http':403,'tampered_object_rejected':True}
    (root/'bundle-cpu-result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
