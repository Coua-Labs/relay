"""Fetch and verify assignment objects without GPU or model dependencies."""
import hashlib
import json
import re
import urllib.request


def get(url, token, path, limit):
    req = urllib.request.Request(url.rstrip('/') + '/' + path, headers={'Authorization': 'Bearer ' + token})
    with urllib.request.urlopen(req, timeout=120) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError('input body exceeds assignment size')
    return data


def validate(item, blob):
    if len(blob) != item['bytes'] or hashlib.sha256(blob).hexdigest() != item['sha256']:
        raise ValueError('input hash mismatch')
    row = json.loads(blob)
    if not isinstance(row,dict) or row.get('id') != item['id']:
        raise ValueError('input ID mismatch')
    return row


def fetch(url, token, assignment, missing=None):
    inputs = assignment['inputs']
    if [item['id'] for item in inputs] != assignment['examples']:
        raise ValueError('input bundle does not match assignment')
    plan_id = assignment['plan_id']
    if not re.fullmatch('[a-f0-9]{64}', plan_id):
        raise ValueError('invalid bundle plan identifier')
    route = 'input-bundle/' + plan_id
    if missing is not None:
        if list(missing) != sorted(set(missing)) or any(i < 0 or i >= len(inputs) for i in missing):
            raise ValueError('invalid missing-example indexes')
        route += '?missing=' + ','.join(map(str, missing))
        inputs = [inputs[i] for i in missing]
    size = sum(item['bytes'] for item in inputs) + len(inputs) + 1
    wire = get(url, token, route, size)
    rows = json.loads(wire)
    if not isinstance(rows, list) or len(rows) != len(inputs):
        raise ValueError('input bundle count mismatch')
    blobs = [json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() for row in rows]
    for item, blob in zip(inputs, blobs):
        validate(item, blob)
    return blobs, len(wire)
