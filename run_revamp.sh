#!/usr/bin/env bash
# Comparison study, in priority order. One phase at a time:  bash run_revamp.sh <phase> [run]
# Phases: setup | bench | smoke-eval | train <run> | evalckpt <run> | final <run> | queue | collect | auto   (see RUNBOOK.md)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"; cd "$ROOT"
DATA=${DATA:-/workspace/data/imagenet100}          # persistent network drive
CACHE=${CACHE:-/scratch/cache}                     # regenerable caches (~45 GB) on the large container disk
OUT=${OUT:-/workspace/outputs_v2}; EVAL=${EVAL:-/workspace/evaluation}; REF=${REF:-/workspace/fid_ref}
STEPS=${STEPS:-100000}                             # set from benchmark.json (RUNBOOK gate 2)
CKPT_EVERY=$((STEPS/4))
STOP=${STOP:-20000}                                # HASTE-style stop: ~20 epochs, matching HASTE's 20-epoch stop for B-size models
SEED=${SEED:-42}
COMMON=(--data-root "$DATA" --cache-dir "$CACHE" --output-dir "$OUT" --steps "$STEPS" --ckpt-every "$CKPT_EVERY" --use-latents --diag-every 1000 --seed "$SEED")
REPA="--mode custom --align patch --teachers dinov2,-,- --gammas 0,0,0"
LARA="--mode custom --align patch --teachers dinov2,clip,mae --gammas 2,1.5,1"
declare -A RUNS=(
  [r1_baseline]="--mode baseline"                                 # vanilla DiT
  [r2_repa]="$REPA"                                               # REPA (Yu et al., ICLR 2025), faithful projector
  [r6_lara_cats]="$LARA --cats"                                   # ours: LARA-DiT + CATS
  [r5_lara]="$LARA"                                               # ours without CATS (ablation)
  [r3_haste]="$REPA --stop-step $STOP"                            # HASTE-style termination (feature alignment only)
  [r4_irepa]="$REPA --projector conv --target-gamma 0.7"          # iREPA-style projector + spatial norm
  [r7_reversed_cats]="--mode custom --align patch --teachers mae,clip,dinov2 --gammas 2,1.5,1 --cats"   # placement ablation
  [r8_repa_cats]="$REPA --cats"                                   # does CATS help a single teacher?
  [r9_lara_cats_irepa]="$LARA --cats --projector conv --target-gamma 0.7"   # ours + iREPA projector/normalisation: do they stack?
)
ORDER=(${RUN_ORDER:-r1_baseline r2_repa r6_lara_cats r5_lara r3_haste r4_irepa r7_reversed_cats r8_repa_cats})   # RUN_ORDER overrides (priority order)
name() { echo "$1_s$SEED"; }
case "${1:-}" in
  setup)
    python -m pytest tests -q
    python scripts/03_precompute_features.py --teacher vae --root "$DATA" --cache "$CACHE"
    for t in dinov2 clip mae; do
      python scripts/03_precompute_features.py --teacher "$t" --tokens --root "$DATA" --cache "$CACHE"
      python scripts/03_precompute_features.py --teacher "$t" --root "$DATA" --cache "$CACHE"      # pooled, for diagnostics
    done
    python scripts/09_make_fid_reference.py --root "$DATA" --out "$REF" --tmp /scratch
    mkdir -p "$EVAL"; python scripts/11_teacher_diagnostics.py --cache-dir "$CACHE" --out "$EVAL/teacher_diagnostics.json" ;;
  bench)
    mkdir -p "$EVAL"; python scripts/10_benchmark.py --data-root "$DATA" --cache-dir "$CACHE" --scratch /scratch/bench_tmp --out "$EVAL/benchmark.json" ;;
  smoke-eval)   # a 2,000-step run, evaluated on 200 samples: exercises training, snapshots and the evaluator end to end
    python scripts/05_train.py $LARA --cats --run-name smoke --data-root "$DATA" --cache-dir "$CACHE" --output-dir /scratch/smoke --steps 2000 --ckpt-every 1000 --use-latents --diag-every 500
    python scripts/07_evaluate.py --checkpoint /scratch/smoke/smoke/checkpoints/step00001000.pt --ref-dir "$REF" --out-root /scratch/smoke/eval --samples 200 --batch-size 100 ;;
  train)
    run="${2:?run: ${ORDER[*]}}"; mkdir -p "$OUT"; ck="$OUT/$(name $run)/checkpoints/last.pt"
    python scripts/05_train.py ${RUNS[$run]} --run-name "$(name $run)" "${COMMON[@]}" $([ -f "$ck" ] && echo --resume "$ck") 2>&1 | tee -a "$OUT/$(name $run).log" ;;
  evalckpt)     # convergence curve: 5k samples at every snapshot
    run="${2:?run}"; python scripts/07_evaluate.py --checkpoint "$OUT/$(name $run)"/checkpoints/step*.pt --ref-dir "$REF" --out-root "$EVAL" --samples 5000 --seed 0 ;;
  final)        # 10k samples, two sampling seeds, at the final checkpoint
    run="${2:?run}"; for s in 0 1; do python scripts/07_evaluate.py --checkpoint "$OUT/$(name $run)/checkpoints/final.pt" --ref-dir "$REF" --out-root "$EVAL" --seed "$s"; done ;;
  queue)        # everything for every run in ORDER (or the runs given), sequentially; skips finished work
    shift; runs=("$@"); [ ${#runs[@]} -eq 0 ] && runs=("${ORDER[@]}")
    for run in "${runs[@]}"; do
      [ -f "$OUT/$(name $run)/checkpoints/final.pt" ] || bash "$0" train "$run"
      bash "$0" evalckpt "$run"; bash "$0" final "$run"; bash "$0" collect
    done ;;
  collect)
    python scripts/12_collect_results.py --eval-root "$EVAL" --out "$EVAL/results" ;;
  auto)         # unattended: wait for the dataset, verify, cache, smoke-test, benchmark, size the runs, then queue
    say() { echo "[auto $(date -u +%FT%TZ)] $*"; }
    while pgrep -f 01_setup_imagenet100 >/dev/null; do sleep 60; done; say "dataset download finished"
    python scripts/02_verify_dataset.py --root "$DATA"; say "dataset verified"
    bash "$0" setup; say "caches + FID reference built"
    bash "$0" smoke-eval; say "smoke run + evaluator OK"
    bash "$0" bench; say "benchmark done"
    STEPS=$(python scripts/13_plan_steps.py --benchmark "$EVAL/benchmark.json" --deadline "${DEADLINE:-2026-12-02T18:00:00+00:00}" --runs ${#ORDER[@]} --reserve-hours "${RESERVE:-12}")
    export STEPS; echo "$STEPS" > "$EVAL/STEPS"; say "STEPS=$STEPS; starting queue"
    bash "$0" queue; say "queue finished" ;;
  *) sed -n '2,3p' "$0"; exit 1 ;;
esac
