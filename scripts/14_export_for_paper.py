#!/usr/bin/env python3
"""Pack everything the paper needs into one small JSON file (fetched back to the writing machine).

Contents: every evaluation metrics.json (minus nothing), the run length, benchmark, teacher diagnostics, FID-reference
manifest (incl. class list), installed versions, and per-run training scalars downsampled to <= --points per tag.
"""
from __future__ import annotations
import argparse,datetime as dt,json,subprocess,sys
from pathlib import Path

TAGS=('loss/diffusion','loss/total','loss/align_','weight/lambda_','contrib/','cats/','grad/','perf/it_per_s')

def scalars(log_dir,points):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea=EventAccumulator(str(log_dir),size_guidance={'scalars':0}).Reload(); out={}
    for tag in ea.Tags()['scalars']:
        if not tag.startswith(TAGS): continue
        ev=ea.Scalars(tag); k=max(1,len(ev)//points)
        out[tag]=[[e.step,round(e.value,6)] for e in ev[::k]]+([[ev[-1].step,round(ev[-1].value,6)]] if (len(ev)-1)%k else [])
    return out

def load(p):
    p=Path(p); return json.loads(p.read_text()) if p.exists() else None

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--eval-root',default='/workspace/evaluation'); ap.add_argument('--runs-root',default='/workspace/outputs_v2')
    ap.add_argument('--ref-dir',default='/workspace/fid_ref'); ap.add_argument('--points',type=int,default=400); ap.add_argument('--out',default='/workspace/paper_bundle.json'); a=ap.parse_args()
    ev=Path(a.eval_root); runs=Path(a.runs_root)
    b={'created':dt.datetime.now(dt.timezone.utc).isoformat(),
       'steps':int((ev/'STEPS').read_text()) if (ev/'STEPS').exists() else None,
       'benchmark':load(ev/'benchmark.json'),'teacher_diagnostics':load(ev/'teacher_diagnostics.json'),'reference':load(Path(a.ref_dir)/'reference.json'),
       'metrics':[json.loads(p.read_text()) for p in sorted(ev.glob('*/metrics.json'))],
       'configs':{d.name:load(d/'config.json') for d in sorted(runs.glob('*')) if (d/'config.json').exists()},
       'scalars':{d.parent.name:scalars(d,a.points) for d in sorted(runs.glob('*/logs'))},
       'versions':subprocess.run([sys.executable,'-m','pip','list','--format=freeze'],capture_output=True,text=True).stdout.splitlines()}
    b['versions']=[v for v in b['versions'] if v.split('==')[0].lower() in {'torch','torchvision','timm','open-clip-torch','open_clip_torch','diffusers','clean-fid','numpy','scipy'}]
    Path(a.out).write_text(json.dumps(b)); print(f"wrote {a.out}: {len(b['metrics'])} evaluations, runs={list(b['scalars'])}, {Path(a.out).stat().st_size/1e6:.2f} MB")
if __name__=='__main__': main()
