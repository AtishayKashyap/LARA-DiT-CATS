# Conflict-Aware Representation Alignment for Efficient Training of Diffusion Transformers

Capstone project (RCPG 2026-6), Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology, Patiala.
Atishay Kashyap, under the mentorship of Dr. Rahul Nijhawan.

Representation alignment (REPA) speeds up diffusion transformer training by pulling one hidden layer towards a frozen DINOv2 encoder. Later in training this extra loss starts to work against the denoising loss. This repository measures that conflict where the alignment loss acts and removes only the conflicting part.

**CATS-P**, the method developed here, has three parts:

1. **Spatial alignment.** Block 3 of a DiT-B/4 is aligned to DINOv2 patch tokens through a 3×3 conv projector, with a decaying weight.
2. **Conflict-aware gate (CATS).** Every 10 steps it measures the cosine between the denoising and alignment gradients at the aligned hidden state, smooths it, and gates the alignment weight.
3. **Per-sample gradient projection.** In every backward pass, if a sample's alignment gradient points against its denoising gradient, only the opposing component is removed. There is no extra forward or backward pass: it is one custom autograd function and one tensor hook (`src/training/losses.py`).

![System architecture](results/final/d_architecture.png)

## Results (ImageNet-100, DiT-B/4, 200K steps)

All ten configurations were trained in this code base with the same data, initialisation seed, schedule and sampler. The numbers are the mean of two sampling seeds, 10,000 samples each, seed-42 models. FID-train is measured against 50,000 training images and FID-val against the 5,000 validation images.

| Method | FID-train ↓ | FID-val ↓ | Precision ↑ | Recall ↑ | IS ↑ |
|---|---|---|---|---|---|
| Vanilla DiT | 49.99 | 47.25 | 0.337 | 0.646 | 25.7 |
| REPA | 35.22 | 33.91 | 0.383 | 0.653 | 35.2 |
| HASTE-style (stop at 20K) | 32.33 | 31.38 | 0.394 | 0.638 | 36.2 |
| LARA-DiT (multi-teacher) | 32.48 | 31.52 | 0.387 | 0.653 | 37.1 |
| LARA-DiT + CATS | 32.09 | 31.12 | 0.392 | 0.644 | 37.8 |
| LARA-DiT + CATS + conv | 35.16 | 34.25 | 0.368 | 0.659 | 37.4 |
| iREPA-style + stop | 29.54 | 28.93 | 0.404 | 0.646 | 38.5 |
| iREPA-style | 28.64 | 28.13 | 0.394 | 0.664 | 39.9 |
| CATS-S (CATS-P without projection) | 26.15 | 25.99 | 0.410 | 0.646 | 41.5 |
| **CATS-P** | **25.38** | **25.27** | **0.414** | 0.650 | **42.1** |

![Final FID](results/final/r_fid_bar.png)

- CATS-P has the lowest FID of all ten configurations. It is 3.3 points (11%) better than the strongest baseline, iREPA-style.
- It also has the highest precision and Inception Score. Its recall is within 0.014 of the best.
- At 100K steps CATS-P already beats the vanilla DiT at 200K steps (FID 45.12 against 51.87 on 5,000 samples), so it gets there in about half the steps.

### Second training seed

The baselines and CATS-P were also trained with seed 43 to measure run-to-run variation. CATS-P wins with both seeds:

| Method | FID-train, seed 42 | FID-train, seed 43 | Mean |
|---|---|---|---|
| iREPA-style | 28.64 | 29.42 | 29.03 |
| **CATS-P** | **25.38** | **26.71** | **26.05** |

The gap is 3.3 and 2.7 FID for the two seeds (about 3.0 on average, roughly 10%). CATS-P keeps the highest precision (0.413) and Inception Score (41.5) on seed 43.

### Second dataset: FFHQ

To check that the method carries over, the main configurations were retrained on FFHQ faces at 256×256 (unconditional, no guidance, 100K steps, seed 42; HASTE-style stops at 10K). Same sampler and metrics, mean of two sampling seeds with 10,000 samples each.

| Method | FID-train ↓ | FID-val ↓ | Precision ↑ | Recall ↑ |
|---|---|---|---|---|
| Vanilla DiT | 24.76 | 27.63 | 0.619 | 0.383 |
| REPA | 21.88 | 24.83 | 0.623 | 0.399 |
| iREPA-style + stop | 21.69 | 24.63 | 0.630 | 0.409 |
| HASTE-style | 21.64 | 24.57 | 0.627 | 0.397 |
| iREPA-style | 20.20 | 23.15 | 0.637 | 0.400 |
| **CATS-P** | **20.01** | **22.94** | **0.644** | **0.410** |

CATS-P again has the best FID, precision and recall. On FFHQ its lead over iREPA-style is small (0.19 FID, one training seed), so the two are close; both are well ahead of vanilla DiT and REPA.
- Throughput on an H100 MIG 3g.40gb slice: vanilla 17.1 it/s, iREPA-style 15.5 it/s, CATS-P about 15.1 it/s.

![Convergence](results/final/r_convergence.png)

Uncurated samples: every column uses the same noise, and CATS-P is the bottom row.

![Samples](results/final/fig_samples.png)

All metrics are in [`results/final/results_all.csv`](results/final/results_all.csv). Absolute FIDs are for a base-size model on a 100-class dataset and are not comparable with published ImageNet-1K numbers. Only the ranking under identical conditions is.

### What the comparison showed

- Conflict between the two losses is real but local. Over all network weights the two gradients look almost unrelated; at the aligned hidden state the conflict is clear. That is why CATS measures and projects there.
- Removing only the conflicting component works better than switching alignment off (HASTE-style) or scaling the whole loss (CATS alone).
- The earlier multi-teacher design (LARA-DiT: DINOv2, CLIP and MAE at three depths) did not beat a single DINOv2 teacher with a spatial projector. Pooled CLIP and MAE targets carry little class information, so the deeper tiers were pulled towards weak targets.

## Repository layout

```
src/              DiT-B/4, teachers and projection heads, losses (CATS, conflict projection), diffusion, trainer
scripts/          00-14: environment checks, data setup, latent/feature caching, training, evaluation, export
tests/            CPU unit tests (pytest), including the conflict projection
run_revamp.sh     launcher for every configuration and phase (see RUNBOOK.md)
results/final/    final metrics and figures
results/original_runs/   logs and metrics of the pilot study
```

## Setup

Python 3.10 or newer with a CUDA build of PyTorch 2.4 or newer. Install PyTorch for your CUDA version first, then:

```bash
pip install -r requirements.txt
python -m pytest tests -q          # CPU only, 28 tests
```

ImageNet-100 goes in `<root>/{train,val}/<class>/*.JPEG`. `scripts/01_setup_imagenet100.py` downloads it from Kaggle with your own `~/.kaggle/kaggle.json`.

## Running

```bash
bash run_revamp.sh setup                                         # data checks, VAE latents, DINOv2 tokens, FID references
STEPS=200000 SEED=42 bash run_revamp.sh queue r14_spatial_cats_p  # train CATS-P, evaluate snapshots and final model
bash run_revamp.sh collect                                       # all metrics -> evaluation/results_all.csv
```

`r14_spatial_cats_p` is CATS-P. The same command trains any other configuration in `run_revamp.sh` (`r1_baseline`, `r2_repa`, `r3_haste`, `r4_irepa`, ...). [RUNBOOK.md](RUNBOOK.md) covers inputs, stopping and resuming, and troubleshooting.

The training flags behind CATS-P:

```bash
python scripts/05_train.py --mode custom --align patch --teachers dinov2,-,- --gammas 2,0,0 \
    --projector conv --target-gamma 0.7 --cats --conflict-project --use-latents ...
```

## Reproducibility

- **Seeded sampling.** The sampler takes one seeded generator for every random draw, so every model is evaluated on identical noise. Each evaluation writes a manifest with the seed, checkpoint hash and sampler settings.
- **Paired augmentation.** Each training image always gets the same crop and flip (seed 42 + index), so the cached VAE latents and teacher tokens match the student's input. Caches record their image order and seed, and loading fails if either doesn't match.
- **Caching.** Latents and teacher tokens are computed once. This took training from 1.8 to 17.1 it/s.
- Checkpoints are not included (about 2 GB each).

## Related work

This work builds on [REPA](https://arxiv.org/abs/2410.06940) (Yu et al., ICLR 2025), [HASTE](https://arxiv.org/abs/2505.16792) and [iREPA](https://arxiv.org/abs/2512.10794). The conflict projection follows the idea of [PCGrad](https://arxiv.org/abs/2001.06782) (Yu et al., NeurIPS 2020), applied per sample to a hidden representation. The model follows [DiT](https://arxiv.org/abs/2212.09748) (Peebles and Xie, ICCV 2023), and the teacher is [DINOv2](https://arxiv.org/abs/2304.07193).

## Citation

```bibtex
@misc{kashyap2026cats,
  title  = {Conflict-Aware Representation Alignment for Efficient Training of Diffusion Transformers},
  author = {Kashyap, Atishay},
  year   = {2026},
  note   = {Capstone project, Thapar Institute of Engineering and Technology},
  url    = {https://github.com/AtishayKashyap/LARA-DiT-CATS}
}
```

## License

MIT, see [LICENSE](LICENSE). DINOv2, CLIP, MAE, the SD-VAE and ImageNet are under their own licences and terms.
