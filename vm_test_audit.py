"""Audit committed Project5 VM-test receipts against the pinned example schedule."""

import argparse
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

from scheduling import global_rows


def audit(job, assets):
    training = json.loads((job / 'manifest.json').read_text())['training']
    workers = training['workers']
    pools = {role: json.loads((assets / 'data' / f'{role}.json').read_text())
             for role in ('host', 'guest')}
    database = (job / 'state.sqlite').resolve().as_uri() + '?mode=ro'
    results = []
    with closing(sqlite3.connect(database, uri=True)) as connection:
        commits = connection.execute('SELECT step, metadata FROM commits ORDER BY step').fetchall()
        expected_steps = list(range(training['max_steps']))
        assert [step for step, _ in commits] == expected_steps, 'Incomplete commit sequence'
        receipt_count, = connection.execute('SELECT count(*) FROM receipts').fetchone()
        assert receipt_count == len(expected_steps) * len(workers), 'Unexpected receipt count'

        for step, blob in commits:
            commit = json.loads(blob)
            plan = commit['plan']
            rows = global_rows(pools, step, training['global_batch'])
            expected = {row['id']: sum(label != -100 for label in row['labels'][1:])
                        for row in rows}
            assert plan['global_examples'] == list(expected), f'Wrong batch order at step {step}'
            receipts = connection.execute(
                'SELECT worker, count, metadata FROM receipts WHERE step=? ORDER BY worker', (step,)
            ).fetchall()
            assert [role for role, _, _ in receipts] == sorted(workers), f'Wrong roles at step {step}'
            seen = []
            adapter_hashes = set()
            target_counts = {}
            for role, count, metadata in receipts:
                receipt = json.loads(metadata)
                examples = receipt['examples']
                assert receipt['version'] == receipt['step'] == step, f'Wrong version at step {step}'
                assert receipt['plan_id'] == plan['plan_id'], f'Wrong plan at step {step}'
                assert examples == plan['assignments'][role], f'Wrong examples for {role} at step {step}'
                assert count == sum(expected[example] for example in examples), f'Wrong targets at step {step}'
                assert math.isfinite(receipt['loss_sum']), f'Non-finite loss at step {step}'
                seen.extend(examples)
                adapter_hashes.add(receipt['adapter_sha256'])
                target_counts[role] = count
            assert sorted(seen) == sorted(expected), f'Missing or duplicate examples at step {step}'
            assert len(adapter_hashes) == 1, f'Workers used different adapters at step {step}'
            assert commit['valid_targets'] == sum(expected.values()), f'Wrong total targets at step {step}'
            batch_hash = hashlib.sha256(json.dumps(list(expected)).encode()).hexdigest()
            results.append({'step': step, 'split': plan['split'], 'targets': target_counts,
                            'ordered_batch_sha256': batch_hash, 'adapter_sha256': adapter_hashes.pop()})
    return {'pass': True, 'job': job.name, 'workers': workers, 'steps': results}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('--assets', type=Path, default=Path('artifacts/qwen'))
    args = parser.parse_args()
    print(json.dumps(audit(args.job, args.assets), indent=2))
