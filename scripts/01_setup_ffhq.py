#!/usr/bin/env python3
"""FFHQ at 256x256 (70,000 faces) from the Hugging Face mirror merkol/ffhq-256, laid out for ImageFolder:
  <root>/train/face/00000.png ... 64999   (65,000 images: training)
  <root>/val/face/65000.png  ... 69999    (5,000 held-out images: FID-val and method selection)
One class folder = unconditional training (--num-classes 1). The split is by the mirror's row order, fixed here."""
from __future__ import annotations
import argparse,io
from pathlib import Path
from PIL import Image

N,N_VAL,REPO=70000,5000,'merkol/ffhq-256'

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',default='/scratch/data/ffhq'); a=ap.parse_args()
    root=Path(a.root); done=root/'.complete'
    if done.exists(): print('FFHQ already prepared at',root); return
    from huggingface_hub import snapshot_download
    import pyarrow.parquet as pq
    raw=Path(snapshot_download(REPO,repo_type='dataset',local_dir=root/'raw',allow_patterns=['data/*.parquet']))
    shards=sorted((raw/'data').glob('*.parquet'))
    if not shards: raise SystemExit(f'no parquet shards in {raw}')
    n_total,n_val=N,N_VAL; tr=root/'train'/'face'; va=root/'val'/'face'; tr.mkdir(parents=True,exist_ok=True); va.mkdir(parents=True,exist_ok=True)
    i=0
    for s in shards:
        t=pq.read_table(s); col=next(c for c in t.column_names if isinstance(t.column(c)[0].as_py(),dict) and 'bytes' in t.column(c)[0].as_py())
        for v in t.column(col).to_pylist():
            im=Image.open(io.BytesIO(v['bytes'])).convert('RGB')
            if im.size!=(256,256): raise SystemExit(f'row {i}: size {im.size}, expected 256x256')
            out=(va if i>=n_total-n_val else tr)/f'{i:05d}.png'
            if v['bytes'][:8]==b'\x89PNG\r\n\x1a\n': out.write_bytes(v['bytes'])   # already PNG: keep the exact bytes
            else: im.save(out)
            i+=1
        print(f'{s.name}: {i} images so far',flush=True)
    if i!=n_total: raise SystemExit(f'expected {n_total} images, got {i}')
    done.touch(); print(f'FFHQ prepared at {root}: {n_total-n_val} train, {n_val} val')
if __name__=='__main__': main()
