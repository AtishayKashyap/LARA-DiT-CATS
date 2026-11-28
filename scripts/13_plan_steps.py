#!/usr/bin/env python3
"""Pick the training length for the queue from measured throughput and the time left on the GPU allocation.

Per run the queue spends: train(STEPS) + 4 snapshot evals of 5k samples + 2 final evals of 10k samples (= 4 x E10k).
STEPS = largest multiple of 20,000 (so STEPS/4 snapshots land on 5k-step boundaries) such that all runs fit in
(deadline - now - reserve), clamped to [min, max]. Prints STEPS on stdout; reasoning goes to stderr.
"""
from __future__ import annotations
import argparse,datetime as dt,json,sys

def plan(its,eval10k_h,hours_left,runs,reserve_h,lo=40000,hi=200000,quantum=20000):
    eval_h=runs*4*eval10k_h
    per_run_train_h=(hours_left-reserve_h-eval_h)/runs
    steps=int(per_run_train_h*3600*its)//quantum*quantum
    return max(lo,min(hi,steps)),{'eval_hours_total':eval_h,'train_hours_per_run':per_run_train_h,'raw_steps':per_run_train_h*3600*its}

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--benchmark',required=True); ap.add_argument('--deadline',required=True,help='ISO time, e.g. 2026-12-02T18:00:00+00:00')
    ap.add_argument('--runs',type=int,default=8); ap.add_argument('--reserve-hours',type=float,default=12); ap.add_argument('--setting',default='lara_patch_latents'); a=ap.parse_args()
    b=json.load(open(a.benchmark)); its=b['train_it_per_s'][a.setting]; e10=b['projected_hours']['eval_10k_samples']
    left=(dt.datetime.fromisoformat(a.deadline)-dt.datetime.now(dt.timezone.utc)).total_seconds()/3600
    steps,info=plan(its,e10,left,a.runs,a.reserve_hours)
    print(json.dumps({'it_per_s':its,'eval10k_h':e10,'hours_left':left,'runs':a.runs,**info,'STEPS':steps},indent=1),file=sys.stderr)
    print(steps)

if __name__=='__main__':
    if len(sys.argv)>1: main()
    else:   # self-check, worked by hand
        s,i=plan(its=2.0,eval10k_h=0.5,hours_left=100,runs=8,reserve_h=12)   # eval 16h; (100-12-16)/8 = 9h; 9*3600*2 = 64,800 -> 60,000
        assert s==60000 and abs(i['train_hours_per_run']-9)<1e-9, (s,i)
        assert plan(4.0,0.5,180,8,12)[0]==200000     # 19h*3600*4 = 273,600 -> capped at 200k
        assert plan(1.0,0.5,40,8,12)[0]==40000       # negative/too little time -> floor 40k
        print('plan self-check ok')
