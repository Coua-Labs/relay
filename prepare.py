"""Host-only preparation. No model or source data is embedded in the image."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def fixture(root, examples=64):
    rows = []
    for i in range(examples):
        length = 4 + i % 9
        tokens = [(i * 3 + j * 5) % 19 for j in range(length)]
        labels = [t if j % 4 != 2 else -100 for j, t in enumerate(tokens)]
        rows.append({'id': f'fixture-train-{i:04d}', 'tokens': tokens, 'labels': labels})
    for role, subset in [('host', rows[::2]), ('guest', rows[1::2])]:
        write(root / f'data/{role}.json', subset)
    write(root / 'data/validation.json', [dict(r, id=r['id'].replace('train', 'val')) for r in rows[:8]])
    write(root / 'source.json', {'model_revision': 'fixture-v1-seed315',
        'tokenizer_revision': 'integer-vocabulary-19-v1', 'dataset_revision': 'generated-v1',
        'preprocessing': 'length=4+i%9; token=(3i+5j)%19; labels j%4==2 ignored; even/odd ownership',
        'validation_note': 'synthetic smoke only; overlaps token patterns, not quality evaluation'})


def real(root, model_revision=None, data_revision=None):
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer
    import pyarrow.parquet as pq
    api = HfApi()
    model_revision = model_revision or api.model_info('Qwen/Qwen2.5-0.5B').sha
    data_revision = data_revision or api.dataset_info('Salesforce/wikitext').sha
    model_dir = root / 'model'
    snapshot_download('Qwen/Qwen2.5-0.5B', revision=model_revision, local_dir=model_dir,
        allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.tiktoken', 'LICENSE', 'README.md'])
    source = root / 'source'
    snapshot_download('Salesforce/wikitext', repo_type='dataset', revision=data_revision,
        local_dir=source, allow_patterns=['wikitext-2-raw-v1/*', 'README.md'])
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    sizes = {}
    for split, limit in [('train', 1024), ('validation', 64)]:
        files = sorted((source / 'wikitext-2-raw-v1').glob(f'{split}-*.parquet'))
        assert files, split
        # Pack splits independently. Preserve original row order, including empty rows.
        text = '\n'.join(x for f in files for x in pq.read_table(f)['text'].to_pylist())
        tokens = tok(text, add_special_tokens=False)['input_ids']
        windows = min(len(tokens) // 128, limit)
        rows = []
        for i in range(windows):
            ids = tokens[128*i:128*(i+1)]
            rows.append({'id': f'{data_revision}:{split}:{i:06d}', 'tokens': ids, 'labels': ids})
        sizes[split] = {'source_tokens': len(tokens), 'selected_windows': windows,
            'discarded_tail_tokens': len(tokens) % 128}
        if split == 'train':
            write(root / 'data/host.json', rows[::2])
            write(root / 'data/guest.json', rows[1::2])
        else:
            write(root / 'data/validation.json', rows)
    write(root / 'source.json', {'model': 'Qwen/Qwen2.5-0.5B', 'model_revision': model_revision,
        'tokenizer_revision': model_revision, 'dataset': 'Salesforce/wikitext',
        'dataset_config': 'wikitext-2-raw-v1', 'dataset_revision': data_revision,
        'preprocessing': 'join raw rows with newline; no special tokens; independent contiguous nonoverlapping 128-token windows; first 1024 train/64 validation; drop tail; even/odd ownership; wrap full batches without shuffle',
        'preparation_environment': {name: __import__('importlib.metadata',fromlist=['version']).version(name)
                                    for name in ['transformers','huggingface-hub','pyarrow']},
        'sizes': sizes, 'source_files': {p.relative_to(root).as_posix(): {'sha256': digest(p), 'bytes': p.stat().st_size}
            for p in sorted(source.rglob('*.parquet'))}})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('workload', choices=['fixture', 'qwen'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--model-revision')
    p.add_argument('--data-revision')
    p.add_argument('--examples',type=int,default=64)
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    if a.workload == 'fixture':
        fixture(a.root,a.examples)
    else:
        real(a.root,a.model_revision,a.data_revision)
    print(json.dumps({'prepared': a.workload, 'root': str(a.root)}))
