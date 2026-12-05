# Runbook

How to run the experiments in this repository on a single GPU, from raw data to the final results table. Every step goes through `run_revamp.sh`. Run it from the repository root.

## Inputs

| Input | Where | Notes |
|---|---|---|
| ImageNet-100 | `$DATA/{train,val}/<class>/*.JPEG` | `scripts/01_setup_imagenet100.py` downloads it (needs your own `~/.kaggle/kaggle.json`) |
| Stable Diffusion VAE (`stabilityai/sd-vae-ft-ema`) | downloaded on first use | frozen, used only to build the latent cache |
| DINOv2 ViT-B/14 | downloaded on first use | frozen teacher, used only to build the token cache |
| Disk | about 45 GB in `$CACHE`, about 2 GB per checkpoint in `$OUT` | caches can be rebuilt at any time |

Paths are set by environment variables, with defaults at the top of `run_revamp.sh`:
`DATA`, `CACHE`, `OUT` (checkpoints), `EVAL` (metrics), `REF` (FID reference), `STEPS`, `SEED`, `RUN_ORDER`.

## Execution steps

```bash
# 1. environment and data
python scripts/00_check_gpu.py
python -m pytest tests -q                    # 28 CPU tests

# 2. one-time setup: dataset check, VAE latents, DINOv2 tokens, 50k FID reference, teacher diagnostics
bash run_revamp.sh setup

# 3. optional: end-to-end smoke test and throughput benchmark
bash run_revamp.sh smoke-eval                # 2,000-step run evaluated on 200 samples
bash run_revamp.sh bench                     # writes evaluation/benchmark.json

# 4. train and evaluate CATS-P (the final method)
STEPS=200000 SEED=42 bash run_revamp.sh queue r14_spatial_cats_p

# 5. the compared configurations, in one queue
STEPS=200000 SEED=42 RUN_ORDER="r1_baseline r2_repa r3_haste r4_irepa r10_irepa_stop r5_lara r6_lara_cats r9_lara_cats_irepa r13_spatial_cats" bash run_revamp.sh queue

# 6. collect every metric into evaluation/results_all.csv
bash run_revamp.sh collect
```

For each run, `queue` trains the model, evaluates the snapshots at 50K, 100K, 150K and 200K steps (5,000 samples each), then runs the final evaluation (10,000 samples, two sampling seeds). The separate phases `train <run>`, `evalckpt <run>` and `final <run>` do the same steps one at a time.

Outputs per run:
- `$OUT/<run>_s<seed>/`: checkpoints and TensorBoard logs. `tensorboard --logdir $OUT` shows the losses, alignment weight, CATS gate and gradient cosines.
- `$EVAL/<run>_s<seed>__<ckpt>__seed<k>_n<N>_k250/`: `metrics.json` (FID-train, FID-val, precision, recall, IS), `manifest.json` (seed, checkpoint hash, sampler settings) and the first 100 generated images.

## Starting, stopping and resuming

- **Start** long jobs so they survive a closed browser or SSH session:
  `nohup bash run_revamp.sh queue r14_spatial_cats_p > queue.log 2>&1 &`
- **Stop**: `pkill -f run_revamp.sh; pkill -f 05_train.py` (or Ctrl+C in the foreground).
- **Resume** by running the same command again. Training restarts from the last saved checkpoint, including the optimiser, EMA, CATS state and random generators. Evaluations whose `metrics.json` already exists are skipped.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `unable to allocate shared memory` / `No space left on device` while caching | `/dev/shm` is small in many containers (2 GB here) | caching already uses `--workers 4 --batch-size 64`; lower these further if needed |
| `Missing cache ... (+ .json)` after a crash during caching | an interrupted cache left a file without its manifest | rerun `bash run_revamp.sh setup`: a cache without its `.json` manifest is treated as incomplete and rebuilt |
| `Cache order mismatch` or `Cache seed mismatch` at load time | cache built with a different image list or augmentation seed | rebuild with `bash run_revamp.sh setup` |
| training slower than about 15 it/s | not training from cached latents | check that the run uses `--use-latents` (the launcher sets it) |
| disk fills during a queue | intermediate checkpoints | delete `checkpoints/step*.pt` after their snapshot is evaluated; keep `final.pt` |
| CUDA out of memory | other jobs on the same GPU slice | wait for the GPU to free up; batch size 128 is fixed on purpose so every run stays comparable |
