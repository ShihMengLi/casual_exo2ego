#!/usr/bin/env python3
"""Create or verify the checksummed release-asset inventory without uploading."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,hashlib,json

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--output',type=Path)
    p.add_argument('--weights-only', action='store_true', help='Verify only the model weights')
    a=p.parse_args()
    if a.weights_only and not a.verify:
        p.error('--weights-only requires --verify')
    root=Path(__file__).resolve().parents[1];dest=a.output or root/'assets.json'
    if a.verify:
        items=json.loads(dest.read_text())['files']
        if a.weights_only:
            items = [item for item in items if item['path'].startswith('weights/')]
            if not items:
                raise ValueError('The asset inventory contains no weights')
        for e in items:
            path=root/e['path']
            if not path.is_file() or path.stat().st_size!=e['bytes'] or sha(path)!=e['sha256']:raise ValueError(f'Asset mismatch: {path}')
        print(f'Verified {len(items)} assets');return
    paths=[]
    for d in ['weights','runtime','examples/videos']:
        paths.extend(p for p in (root/d).rglob('*') if p.is_file() and not p.is_symlink())
    def record(p):
        e=dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=sha(p));print(e['path'],flush=True);return e
    with ThreadPoolExecutor(max_workers=2) as pool:files=list(pool.map(record,sorted(paths)))
    dest.write_text(json.dumps(dict(schema='casual_exo2ego_assets_v1',files=files),indent=2)+'\n')

if __name__=='__main__':main()
