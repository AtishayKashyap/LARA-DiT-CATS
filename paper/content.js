// CATS manuscript. Markup: **bold**, *italic*, [@key] citations, x_{sub}, x^{sup}, ⟦to-do once results exist⟧.
// Every result number comes from results/paper_bundle.json (scripts/14_export_for_paper.py); none is typed by hand.
const fs = require("fs"), path = require("path");
const BP = path.join(__dirname, "results", "paper_bundle.json");
const B = fs.existsSync(BP) ? JSON.parse(fs.readFileSync(BP, "utf8")) : { metrics: [], scalars: {} };
const P = (s) => `⟦${s}⟧`;
const SEED = "_s42";                    // training seed used for single-run traces (CATS, gradients, throughput)
const TRAIN_SEEDS = ["_s42", "_s43"];  // tables average over every training seed that has finished
const R9 = "r9_lara_cats_irepa";   // single-seed follow-up: LARA-DiT + CATS with the iREPA-style projector
const hasR9 = B.metrics.some((m) => m.run === R9 + "_s42" && m.samples === 10000);
const RUNS = ["r1_baseline", "r2_repa", "r3_haste", "r4_irepa", "r5_lara", "r6_lara_cats", ...(hasR9 ? [R9] : [])];
const NAME = { r1_baseline: "Vanilla DiT", r2_repa: "REPA [@yu2025repa]", r3_haste: "HASTE-style [@wang2025haste]", r4_irepa: "iREPA-style [@singh2025irepa]", r5_lara: "LARA-DiT (no CATS)", r6_lara_cats: "**LARA-DiT + CATS (ours)**", r9_lara_cats_irepa: "**LARA-DiT + CATS + iREPA projector (ours)**" };
const STEPS = B.steps;
const kSteps = STEPS ? `${STEPS / 1000}K` : P("S");
const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
const sdev = (v) => { const m = mean(v); return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1)); };
const rowsOf = (run, samples, seed = SEED) => B.metrics.filter((m) => m.run === run + seed && m.samples === samples);
const finalRows = (run, seed) => { const r = rowsOf(run, 10000, seed); if (!r.length) return []; const top = Math.max(...r.map((m) => m.step)); return r.filter((m) => m.step === top); };
// Per training seed: mean over its sampling seeds. Reported: mean ± std across training seeds when ≥2 have finished;
// otherwise the single run's mean ± std over sampling seeds, marked † (see table captions).
const seedMeans = (run, key) => TRAIN_SEEDS.map((s) => finalRows(run, s).map((m) => m[key]).filter((x) => x != null)).filter((v) => v.length).map(mean);
const nTrainSeeds = (run) => seedMeans(run, "fid_train50k").length;
function stat(run, key, d = 2) {
  const tm = seedMeans(run, key);
  if (!tm.length) return P("—");
  if (tm.length >= 2) return `${mean(tm).toFixed(d)} ± ${sdev(tm).toFixed(d)}`;
  const v = TRAIN_SEEDS.map((s) => finalRows(run, s).map((m) => m[key]).filter((x) => x != null)).find((x) => x.length);
  return v.length < 2 ? `${mean(v).toFixed(d)}†` : `${mean(v).toFixed(d)} ± ${sdev(v).toFixed(d)}†`;
}
const snap = (run, step, key) => { const v = TRAIN_SEEDS.map((s) => rowsOf(run, 5000, s).find((x) => x.step === step && x.seed === 0)).filter((m) => m && m[key] != null).map((m) => m[key]); return v.length ? mean(v).toFixed(2) : P("—"); };
const allTwoSeeds = RUNS.filter((r) => r !== R9).every((r) => nTrainSeeds(r) >= 2);
// Numbers quoted in the prose, all computed from the bundle.
const F = (r, k = "fid_train50k") => { const v = seedMeans(r, k); return v.length ? mean(v) : NaN; };
const f = (x, d = 1) => (Number.isFinite(x) ? x.toFixed(d) : P("—"));
const S = (r, step) => Number(snap(r, step, "fid_train50k"));
const seedGap = (r) => { const v = seedMeans(r, "fid_train50k"); return v.length > 1 ? Math.abs(v[0] - v[1]) : NaN; };
const TOP = ["r3_haste", "r5_lara", "r6_lara_cats"];
const topSpread = Math.max(...TOP.map((r) => F(r))) - Math.min(...TOP.map((r) => F(r)));
const maxSeedGap = Math.max(...RUNS.map(seedGap).filter(Number.isFinite));
const catsMean = (t, tag, from = 20000) => { const v = TRAIN_SEEDS.flatMap((s) => ((B.scalars["r6_lara_cats" + s] || {})[`cats/${tag}_${t}`] || []).filter((p) => p[0] >= from).map((p) => p[1])); return v.length ? mean(v) : NaN; };
// r9 vs iREPA-style on the same training seed; iREPA's own two-seed gap is the noise yardstick.
const F42 = (r) => { const v = finalRows(r, "_s42").map((m) => m.fid_train50k); return v.length ? mean(v) : NaN; };
const r9d = F42(R9) - F42("r4_irepa"), r9noise = seedGap("r4_irepa");
const r9verdict = !hasR9 ? "" : Math.abs(r9d) <= r9noise
  ? `matches the iREPA-style projector trained with the same seed (${f(F42("r4_irepa"), 2)}): the ${f(Math.abs(r9d), 2)} FID difference is within the ${f(r9noise, 2)} FID gap between iREPA-style’s two training seeds, so adding multi-teacher stratification and CATS to the better projector neither helps nor hurts measurably`
  : r9d < 0
  ? `improves on the iREPA-style projector trained with the same seed (${f(F42("r4_irepa"), 2)}) by ${f(-r9d, 2)} FID, more than the ${f(r9noise, 2)} FID gap between iREPA-style’s two training seeds; with a single training seed for the combination this is suggestive rather than conclusive`
  : `is ${f(r9d, 2)} FID worse than the iREPA-style projector trained with the same seed (${f(F42("r4_irepa"), 2)}), more than the ${f(r9noise, 2)} FID gap between iREPA-style’s two training seeds: adding multi-teacher stratification and CATS to the better projector does not help`;
const anyOff =TRAIN_SEEDS.some((s) => ["early", "mid", "deep"].some((t) => ((B.scalars["r6_lara_cats" + s] || {})[`cats/active_${t}`] || []).some((p) => p[1] < 0.5)));
const snapSteps = STEPS ? [1, 2, 3, 4].map((i) => (STEPS * i) / 4) : [];
const its = (run) => { const s = (B.scalars[run + SEED] || {})["perf/it_per_s"]; if (!s) return P("—"); const v = s.map((p) => p[1]).sort((a, b) => a - b); return v[Math.floor(v.length / 2)].toFixed(2); };
const lastScalar = (run, tag) => { const s = (B.scalars[run + SEED] || {})[tag]; return s ? s[s.length - 1] : null; };
const catsOff = (t) => { const s = (B.scalars["r6_lara_cats" + SEED] || {})[`cats/active_${t}`]; if (!s) return P("—"); const off = s.find((p) => p[1] < 0.5); return off ? `switched off at step ${off[0].toLocaleString("en-US")}` : "active throughout"; };
const TD = B.teacher_diagnostics || {};
const td = (k, f, d = 3) => (TD[k] && TD[k][f] != null ? TD[k][f].toFixed(d) : P("—"));
const gpuH = (r) => STEPS / Number(its(r)) / 3600;   // training hours of one run at its median throughput
const totalGpuH = RUNS.reduce((a, r) => a + gpuH(r) * nTrainSeeds(r), 0);
const BM = (B.benchmark || {}).train_it_per_s || {};
const cacheX = BM.baseline_latents && BM.baseline_images ? BM.baseline_latents / BM.baseline_images : NaN;
const nClasses = B.reference && B.reference.classes ? B.reference.classes.length : null;

module.exports = {
  title: "Conflict-Aware Depth-Stratified Multi-Teacher Representation Alignment for Diffusion Transformers",
  authors: "Atishay Kashyap",
  affiliation: "Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology, Patiala, Punjab, India",
  supervisor: "Supervisor: Dr. Rahul Nijhawan, Assistant Professor-I",
  abstract: `Representation alignment accelerates diffusion-transformer training by regularising an intermediate student layer toward the features of a frozen vision encoder, but existing methods use one teacher at one depth with a fixed or globally terminated weight. We study depth-stratified multi-teacher alignment (LARA-DiT), in which the early, middle and deep tiers of a DiT are aligned at the patch level to DINOv2, CLIP and MAE, and introduce Conflict-Aware Tier Scheduling (CATS), which gates, and can switch off, each tier's alignment weight using the running cosine between that tier's alignment and denoising gradients at its own representation. CATS costs one partial backward pass every ten steps and nothing at inference. On ImageNet-100 with DiT-B/4 (${kSteps} steps), we compare a vanilla DiT, REPA, a HASTE-style early stop, an iREPA-style projector and LARA-DiT with and without CATS in one code base under identical settings, reporting FID against a 50,000-image reference, precision, recall and Inception Score. Every alignment method improves strongly on the vanilla DiT (FID ${f(F("r1_baseline"))}). The iREPA-style projector is best (${f(F("r4_irepa"))}); LARA-DiT with and without CATS (${f(F("r6_lara_cats"))}, ${f(F("r5_lara"))}) improves on always-on REPA (${f(F("r2_repa"))}) but is, within training-seed variation, indistinguishable from a HASTE-style early stop (${f(F("r3_haste"))}). CATS ${anyOff ? "switched off at least one tier" : "never switched a tier off"}, but in both training seeds it halved the weight of the deep (MAE) tier, the only tier whose alignment gradient conflicts with denoising, with no measurable effect on final quality.${hasR9 ? ` Combining LARA-DiT + CATS with the iREPA-style projector (one seed) gives ${f(F42(R9))}, worse than that projector alone (${f(F42("r4_irepa"))}, same seed).` : ""} ${allTwoSeeds ? `Results are means over two training seeds${hasR9 ? " (one for the combined run)" : ""}` : "Some configurations have a single training seed so far"}; code, configurations and logs are released.`,
  keywords: "Diffusion transformers, representation alignment, multi-teacher distillation, gradient conflict, DINOv2, CLIP, masked autoencoders, image generation",

  body: [
  // ------------------------------------------------------------------ 1
  { h1: "1. Introduction" },
  { p: "Diffusion models generate data by learning to reverse a gradual noising process [@ho2020ddpm,@nichol2021iddpm] and underpin state-of-the-art image synthesis [@dhariwal2021adm,@rombach2022ldm]. Diffusion Transformers (DiTs) replace the U-Net denoiser with a Vision Transformer [@dosovitskiy2021vit] over latent patches [@peebles2023dit] and scale predictably, but remain expensive to train. A productive line of work speeds them up with auxiliary objectives on internal representations. **REPA** [@yu2025repa] aligns patch-wise projections of an early student layer with a frozen DINOv2 encoder [@oquab2024dinov2] and reports a more than 17.5-fold speed-up for SiT-XL/2. Its successors refine what is aligned [@chen2025sara,@singh2025irepa,@xu2026srepa], when alignment stops [@wang2025haste], which architecture is aligned [@tian2025urepa] and whether an external teacher is needed [@jiang2025sra,@wang2025disperse,@wu2025reg]." },
  { p: "Two design choices are shared by nearly all of these methods. First, the student is aligned to **one teacher at one depth**, although encoders differ systematically—contrastive and self-distillation models favour global, shape-like features, masked image modelling favours local texture [@park2023ssl]—and REPA’s own ablations show that the teacher and the depth both matter [@yu2025repa]. Second, the alignment weight is either **constant** or **switched off globally** at a fixed step [@wang2025haste], although the evidence that alignment helps early and constrains later [@wang2025haste] suggests that the right amount of alignment changes over time and, plausibly, with depth." },
  { p: "We address both choices. **LARA-DiT** assigns DINOv2, CLIP [@radford2021clip] and MAE [@he2022mae] to the early, middle and deep tiers of a DiT-B/4 and aligns each at the patch level. **Conflict-Aware Tier Scheduling (CATS)** then decides, per tier and online, how much of that alignment to keep: it measures whether the tier’s alignment gradient agrees or conflicts with the denoising gradient at the tier’s own representation, fades the tier out as conflict grows, and switches it off when conflict persists. CATS borrows the gradient-conflict view of multi-task learning [@yu2020pcgrad,@chen2018gradnorm] but applies it as a cheap, depth-resolved schedule rather than as gradient surgery." },
  { p: `Our hypothesis was that matching each depth to a suitable teacher, and withdrawing alignment where it starts to conflict with denoising, would beat single-teacher alignment. The controlled comparison does not support it. Relaxing alignment over training explains most of LARA-DiT’s gain of about ${f(F("r2_repa") - F("r5_lara"), 0)} FID over REPA, a single-teacher early stop does as well, and a better projector matters more than either. CATS does detect conflict, but only mild conflict and only in the deep tier, and acting on it does not change final quality. We report these results in full because they bound what depth-stratified teachers and gradient-based scheduling can add at this scale.` },
  { p: "Our contributions are:" },
  { bullets: [
    "**CATS**, a per-tier, conflict-driven schedule for representation alignment that requires one partial backward pass every ten steps and no inference-time change (Section 3.3).",
    "**A pilot study** of depth-stratified alignment with pooled targets, whose training dynamics motivated CATS: the configuration that imposed the largest deep-tier alignment burden was by far the worst (Section 4).",
    "**A controlled comparison** in which a vanilla DiT, REPA, a HASTE-style early stop, an iREPA-style projector and LARA-DiT with and without CATS share one implementation, data pipeline, schedule, sampler and evaluation protocol (Sections 5–6).",
    "**Analyses** of convergence, fidelity versus diversity, per-tier gradient conflict and the informativeness of each teacher’s targets, plus an audit-driven, fully recorded evaluation pipeline and an open-source release (Sections 6–7).",
  ] },

  // ------------------------------------------------------------------ 2
  { h1: "2. Related Work" },
  { h2: "2.1 Diffusion transformers" },
  { p: "DDPMs [@ho2020ddpm] predict the noise added at each of T steps; improved DDPMs introduced the cosine schedule and timestep respacing [@nichol2021iddpm], and ADM established the ImageNet evaluation protocol still in use [@dhariwal2021adm]. Latent diffusion [@rombach2022ldm] operates in a pretrained autoencoder’s latent space, and classifier-free guidance [@ho2022cfg] trades diversity for fidelity at sampling time. DiT [@peebles2023dit] and SiT [@ma2024sit] established transformer backbones for latent diffusion; MDT [@gao2023mdt] and MaskDiT [@zheng2024maskdit] accelerate them with masking, and VA-VAE [@yao2025vavae] and REPA-E [@leng2025repae] improve the latent space itself." },
  { h2: "2.2 Representation alignment" },
  { p: "Diffusion networks learn discriminative features as a by-product of denoising [@xiang2023ddae]. **REPA** [@yu2025repa] makes this explicit: an MLP projects the hidden state of one early layer—layer 4 for SiT-B/2, layer 8 for SiT-L/2 and SiT-XL/2—and a negative-cosine loss aligns each projected token with the corresponding patch token of a frozen encoder, with constant weight λ = 0.5. On SiT-L/2 (400K iterations, no guidance) its encoder ablation ranks DINOv2-B (FID 9.7) ahead of CLIP-L (11.0) and MAE-L (12.5), and its depth ablation shows FID rising from 10.0 at depth 8 to 12.1 at depth 16. **HASTE** [@wang2025haste] argues that REPA helps early but constrains later, adds attention-map distillation and terminates alignment at a fixed iteration (100K for B-size and 250K for L/XL-size models), optionally triggered by a gradient-angle criterion. **iREPA** [@singh2025irepa] finds across 27 encoders that the spatial structure of the target predicts generation quality better than global semantic accuracy, and replaces REPA’s MLP with a 3×3 convolution and spatially normalises the target tokens. **U-REPA** [@tian2025urepa], **SARA** [@chen2025sara], **sREPA** [@xu2026srepa] and **REG** [@wu2025reg] extend the idea to U-Nets, structural and adversarial objectives, relational geometry and token entanglement; **SRA** [@jiang2025sra], Dispersive Loss [@wang2025disperse] and AHPA [@min2026ahpa] remove the external encoder." },
  { h2: "2.3 Multiple teachers and gradient conflict" },
  { p: "Intermediate-layer hints [@romero2015fitnets] and multi-teacher distillation [@hinton2015kd,@you2017multiteacher] supervise hidden states with one or several teachers; AM-RADIO [@ranzinger2024radio] distils CLIP, DINOv2 and SAM into one backbone with teacher-specific heads. In generation, Align4Gen [@lee2025align4gen] fuses DINOv2 and SAM2.1 features at a single video-DiT layer for modest gains, and PixelDense [@yang2026pixeldense] reports that a flat sum of dense teachers can underperform the best single teacher. When auxiliary objectives compete, multi-task learning balances them by gradient magnitude (GradNorm [@chen2018gradnorm]) or removes conflicting components (PCGrad [@yu2020pcgrad]). CATS uses the same signal—the angle between task gradients—but measures it per depth at the representation each auxiliary loss acts on, and uses it only to schedule weights." },
  { table: {
    caption: "Table 1. Representation-alignment methods compared in this work. All are re-implemented in one code base and trained under identical settings (Section 5).",
    widths: [1900, 1700, 1700, 1900, 2438],
    header: ["Method", "Teacher(s)", "Aligned output", "Projector / target", "Weight schedule"],
    rows: [
      ["REPA [@yu2025repa]", "DINOv2", "Block 3", "3-layer MLP / patch tokens", "Constant λ = 0.5"],
      ["HASTE-style [@wang2025haste]", "DINOv2", "Block 3", "As REPA", "λ = 0.5, stopped at a fixed step"],
      ["iREPA-style [@singh2025irepa]", "DINOv2", "Block 3", "3×3 conv / spatially normalised tokens", "Constant λ = 0.5"],
      ["LARA-DiT", "DINOv2 / CLIP / MAE", "Blocks 3 / 7 / 11", "MLP per tier / patch tokens", "λ₀e^{−γₖs/S}, γ = 2.0 / 1.5 / 1.0"],
      ["**LARA-DiT + CATS (ours)**", "DINOv2 / CLIP / MAE", "Blocks 3 / 7 / 11", "MLP per tier / patch tokens", "λ₀e^{−γₖs/S} · gₖ(s), conflict-gated per tier"],
    ] } },

  // ------------------------------------------------------------------ 3
  { h1: "3. Method" },
  { fig: { path: "figs/fig_method.png", width: 640, caption: "Fig. 1. LARA-DiT with CATS. Each depth tier of the DiT-B/4 student is aligned, token by token, to a different frozen teacher through its own MLP head. CATS gates each tier’s alignment weight using the measured agreement between that tier’s alignment gradient and the denoising gradient, and switches the tier off when conflict persists. All of this is used during training only." } },
  { h2: "3.1 Preliminaries" },
  { p: "Images are encoded by a frozen Stable Diffusion VAE into 32×32×4 latents z₀. A noisy latent z_t = √ᾱ_t z₀ + √(1 − ᾱ_t) ε is formed with the cosine schedule (T = 1000, s = 0.008) [@nichol2021iddpm], and the student ε_θ is trained with" },
  { eq: "L_{diff} = E [ ‖ ε − ε_θ(z_t, t, y) ‖²₂ ]", n: 1 },
  { p: "with labels dropped with probability 0.1 for classifier-free guidance [@ho2022cfg]. The student is DiT-B/4 [@peebles2023dit]: 12 blocks, width 768, 12 heads, 64 tokens on an 8×8 grid, 129.7M parameters." },
  { h2: "3.2 Depth-stratified patch-level alignment (LARA-DiT)" },
  { p: "The blocks are split into three tiers with last blocks b_k ∈ {3, 7, 11}. Let h_k ∈ ℝ^{64×768} be the output of block b_k. Each tier has a frozen teacher f_k—DINOv2 ViT-B/14, CLIP ViT-B/32 or MAE ViT-B/16—whose patch tokens are resampled onto the student’s 8×8 grid and L2-normalised, giving q_k ∈ ℝ^{64×768}. A tier-specific projector g_k (REPA’s three-layer MLP with SiLU, applied per token) maps the student tokens into the teacher space, and the tier loss is the mean token-wise cosine distance" },
  { eq: "L_{align,k} = 1 − (1/64) Σ_n cos( g_k(h_k[n]), q_k[n] )", n: 2 },
  { p: "with the scheduled weight λ_k(s) = λ₀ exp(−γ_k s/S), λ₀ = 0.5 and (γ_early, γ_mid, γ_deep) = (2.0, 1.5, 1.0), so that early tiers are released first. Without CATS, the objective is L = L_{diff} + Σ_k λ_k(s) L_{align,k}." },
  { h2: "3.3 Conflict-Aware Tier Scheduling (CATS)" },
  { p: "A tier’s alignment is useful while moving h_k toward the teacher also helps, or at least does not hinder, denoising; it becomes harmful when the two objectives pull h_k in opposite directions. CATS measures this directly at the representation the alignment loss acts on. Every N steps it computes" },
  { eq: "c_k = cos( ∇_{h_k} L_{diff} ,  ∇_{h_k} L_{align,k} )", n: 3 },
  { p: "over the whole batch, smooths it with an exponential moving average ĉ_k ← β ĉ_k + (1 − β) c_k, and sets the tier’s weight to" },
  { eq: "λ_k(s) = λ₀ exp(−γ_k s/S) · g_k ,   g_k = clip( 1 + ĉ_k / m , 0 , 1 )", n: 4 },
  { p: "A tier therefore keeps its full scheduled weight while its alignment gradient does not oppose denoising (ĉ_k ≥ 0), fades linearly as the conflict approaches the margin m, and contributes nothing beyond it. If ĉ_k stays below −m for P consecutive measurements, the tier is switched off for the rest of training—a per-tier, data-driven counterpart of HASTE’s single global stop [@wang2025haste]. We use N = 10, β = 0.9, m = 0.1 and P = 50 (500 steps) for every tier and did not tune them." },
  { p: "Measuring at h_k rather than on all network weights keeps the cost low: ∇_{h_k} L_{diff} for all tiers comes from one partial backward pass through the blocks above the earliest tier, and ∇_{h_k} L_{align,k} only traverses the projector. CATS adds this pass every N = 10 steps, does not alter the main backward pass, and is discarded at inference. Unlike PCGrad [@yu2020pcgrad] it never modifies gradient directions, and unlike GradNorm [@chen2018gradnorm] it does not equalise magnitudes; it only decides how much of each auxiliary objective to keep." },
  { algo: { title: "Algorithm 1. One training step of LARA-DiT with CATS", lines: [
    "Input: cached latent posterior (μ, log σ²), label y, cached teacher tokens {q_k}, step s",
    "1:  z0 ← μ + σ·ξ;  t ~ U{0..999};  ε ~ N(0, I);  zt ← √ᾱt z0 + √(1−ᾱt) ε;  y ← ∅ w.p. 0.1",
    "2:  (ε̂, {h_b}) ← DiT(zt, t, y)",
    "3:  L ← ‖ε − ε̂‖²",
    "4:  for each active tier k:",
    "        ℓk ← 1 − mean_n cos(g_k(h_bk[n]), q_k[n]);   L ← L + λ0·exp(−γk s/S)·gk·ℓk",
    "5:  if s mod N = 0:            ▷ CATS update; does not change this step's gradient",
    "6:      {∇h_k L_diff} ← autograd(L_diff, {h_bk});   ck ← cos(∇h_k L_diff, ∇h_k ℓk)",
    "7:      ĉk ← β ĉk + (1−β) ck;  gk ← clip(1 + ĉk/m, 0, 1);  if ĉk < −m for P checks: deactivate k",
    "8:  backward(L); clip ‖∇‖ ≤ 1; AdamW step; EMA update",
  ] } },
  { h2: "3.4 Teacher and latent caching" },
  { p: `Teacher tokens and VAE posterior parameters are computed once for every training image and stored, so no teacher or VAE forward pass occurs during training. Each image always receives the same random-resized crop and flip (drawn from a generator seeded with 42 + its index), so cached targets correspond exactly to the student’s view; the training code verifies the order and seed of every cache. Latents are re-sampled from the cached posterior at every step, as the encoder would.${Number.isFinite(cacheX) ? ` On our hardware, caching raises vanilla DiT-B/4 training throughput from ${f(BM.baseline_images, 1)} to ${f(BM.baseline_latents, 1)} it/s (${f(cacheX, 1)}×), which is what made two training seeds per configuration affordable.` : ""}` },

  // ------------------------------------------------------------------ 4
  { h1: "4. Pilot Study: Pooled Multi-Teacher Alignment" },
  { p: "Before developing CATS we trained four DiT-B/4 models for 200,000 steps on ImageNet-100 with a simpler, *pooled* form of alignment: each tier’s tokens were averaged and projected by a linear head onto a single teacher vector. We compared an unaligned baseline, a pooled REPA-style configuration (DINOv2 on the early tier, constant λ = 0.5), pooled LARA-DiT (DINOv2 / CLIP / MAE, decaying λ) and an all-DINOv2 ablation identical to LARA-DiT except that DINOv2 supervised every tier. Table 2 summarises the results; sampling noise was not seeded in this study, and its protocol differs from Section 5, so these numbers are not comparable with Table 4." },
  { table: {
    caption: "Table 2. Pilot study (pooled alignment, 200K steps, one run each; 10,000 samples, FID against 5,000 validation images; legacy protocol).",
    widths: [2700, 1500, 1700, 3738],
    header: ["Configuration", "FID ↓", "IS ↑", "Alignment share of the loss, first 10K steps"],
    rows: [
      ["Baseline", "44.66", "25.81 ± 0.71", "—"],
      ["Pooled REPA-style", "48.86", "25.87 ± 0.95", "34.9%"],
      ["Pooled LARA-DiT", "45.66", "27.37 ± 0.89", "43.5% (mid 0.057, deep 0.027)"],
      ["All-DINOv2", "86.18", "15.42 ± 0.37", "58.9% (mid 0.164, deep 0.165)"],
    ] } },
  { fig: { path: "../results/figures/training_curves.png", width: 600, caption: "Fig. 2. Pilot-study training dynamics. (a) Denoising loss; (b) alignment-weight schedules; (c–e) per-tier alignment losses. DINOv2 targets remain far from matched at every tier, whereas pooled CLIP and MAE targets are matched almost immediately." } },
  { p: "Two observations shaped the present design. First, pooled alignment was weak: the pooled REPA-style model was worse than the baseline, in contrast to REPA’s large gains, consistent with iREPA’s finding that the spatial structure discarded by pooling is what matters [@singh2025irepa]. We therefore align patch tokens here. Second, the all-DINOv2 ablation, which differs from LARA-DiT only in its deeper teachers, nearly doubled FID while carrying a far larger alignment term on the middle and deep tiers. This suggested that the strength of deep-tier alignment—how hard each tier is pulled, for how long—may matter as much as which teacher is used, and that a fixed schedule cannot know this in advance. CATS makes that strength responsive to measured conflict." },

  // ------------------------------------------------------------------ 5
  { h1: "5. Experimental Setup" },
  { h2: "5.1 Data" },
  { p: `We use ImageNet-100 as distributed on Kaggle (ambityga/imagenet100), a 100-class subset of ImageNet [@russakovsky2015imagenet] of the kind used in representation-learning studies [@tian2020cmc], with 130,000 training and 5,000 validation images at 256×256. ${nClasses ? `The FID-reference manifest records all ${nClasses} class folders, and training and validation share the same class-to-index mapping.` : P("Class list confirmed from fid_ref/reference.json.")}` },
  { h2: "5.2 Compared methods" },
  { p: `All ${hasR9 ? "seven" : "six"} configurations share the student, cached latents and targets, optimiser, schedule, seed and evaluation, and differ only in the alignment term (Table 1). REPA aligns DINOv2 tokens at block 3—a third of the way through the network, matching REPA’s layer 4 of 12 for SiT-B/2—through REPA’s MLP with constant λ = 0.5. The HASTE-style variant switches REPA off after 20,000 steps (about 20 epochs, matching HASTE’s 20-epoch stop for B-size models); it omits HASTE’s attention-map distillation, so it isolates the effect of termination. The iREPA-style variant replaces the MLP with a 3×3 convolution over the token grid and applies spatial normalisation (γ = 0.7) to the target tokens. LARA-DiT and LARA-DiT + CATS differ only in CATS.${hasR9 ? " A seventh configuration, trained with one seed after the main comparison, combines LARA-DiT + CATS with the iREPA-style projector and target normalisation on all three tiers." : ""}` },
  { h2: "5.3 Training" },
  { table: {
    caption: "Table 3. Training settings, identical for all configurations.",
    widths: [3600, 6038],
    header: ["Setting", "Value"],
    rows: [
      ["Steps / batch size", `${STEPS ? STEPS.toLocaleString("en-US") : P("S")} / 128 (${STEPS ? Math.round(STEPS * 128 / 130000) : P("≈ epochs")} epochs); chosen from measured throughput to fit the compute allocation`],
      ["Optimiser", "AdamW [@loshchilov2019adamw], lr 1×10⁻⁴, β = (0.9, 0.999), no weight decay, gradient clipping 1.0"],
      ["Precision / EMA", "BF16 autocast; EMA decay 0.9999 with 1,000-step warmup (EMA weights evaluated)"],
      ["Training seeds", allTwoSeeds ? `42 and 43 for every configuration${hasR9 ? " except the combined LARA-DiT + CATS + iREPA projector run (42 only)" : ""}` : "42 for every configuration; 43 where marked (see Table 4)"],
      ["Alignment", "λ₀ = 0.5; projector MLP 768→2048→2048→768 (SiLU); patch tokens on an 8×8 grid"],
      ["CATS", "N = 10, β = 0.9, m = 0.1, P = 50"],
      ["Diagnostics", "Gradient norms and cosines on all DiT weights every 1,000 steps (all aligned runs)"],
      ["Hardware / software", `NVIDIA H100 80GB, MIG 3g.40gb; ${(B.versions || []).filter((v) => /^torch==/.test(v)).join("") || P("PyTorch version")}`],
    ] } },
  { h2: "5.4 Evaluation" },
  { p: "Samples are drawn from the EMA weights with 250-step respaced ancestral DDPM sampling [@nichol2021iddpm] and classifier-free guidance scale 1.5, 100 samples per class. A single seeded generator drives all sampling randomness, so every model receives the identical noise stream for a given seed; seeds, checkpoint hashes and settings are recorded with every result. At each quarter of training we evaluate 5,000 samples (seed 0); at the end we evaluate 10,000 samples with two seeds and report mean ± standard deviation. We report FID [@heusel2017fid] against a 50,000-image class-balanced training reference (ADM-style centre crop) and against the 5,000 validation images, computed with clean-fid [@parmar2022cleanfid]; improved precision and recall [@kynkaanniemi2019pr] (k = 3) against 10,000 training images; and the Inception Score [@salimans2016is] (torchvision Inception-v3, 10 splits; relative use only [@barratt2018is]). FID on ImageNet-100 with these sample sizes is not comparable with ImageNet-1K benchmarks [@chong2020unbiased]." },

  // ------------------------------------------------------------------ 6
  { h1: "6. Results" },
  { h2: "6.1 Main comparison" },
  { table: {
    caption: `Table 4. Final results at ${kSteps} steps (10,000 samples per evaluation, two sampling seeds per run). Values are mean ± std across two training seeds (42, 43); † marks a configuration with one training seed (42), where ± is over sampling seeds only. FID-train uses the 50K training reference; FID-val the 5K validation images.`,
    widths: [2700, 1400, 1300, 1300, 1050, 1050, 838],
    header: ["Method", "FID-train ↓", "FID-val ↓", "IS ↑", "Prec. ↑", "Rec. ↑", "it/s"],
    rows: RUNS.map((r) => [NAME[r], stat(r, "fid_train50k"), stat(r, "fid_val5k"), stat(r, "is_mean"), stat(r, "precision_train", 3), stat(r, "recall_train", 3), its(r)]),
  } },
  { fig: { path: "figs/fig_final.png", width: 620, caption: "Fig. 3. Final FID, IS, precision and recall (bars: mean over training seeds of each seed’s two-sampling-seed mean; error bars: standard deviation across training seeds)." } },
  { p: `The iREPA-style projector is clearly the best configuration (FID-train ${f(F("r4_irepa"), 2)}), ${f(F("r6_lara_cats") - F("r4_irepa"))} below LARA-DiT + CATS. **Our method does not outperform the strongest baseline.** The three configurations that relax alignment over training—HASTE-style (${f(F("r3_haste"), 2)}), LARA-DiT (${f(F("r5_lara"), 2)}) and LARA-DiT + CATS (${f(F("r6_lara_cats"), 2)})—form a second group about ${f(F("r2_repa") - F("r6_lara_cats"), 0)} FID ahead of always-on REPA (${f(F("r2_repa"), 2)}) and about ${f(F("r1_baseline") - F("r6_lara_cats"), 0)} ahead of the vanilla DiT (${f(F("r1_baseline"), 2)}). Within that group the spread (${f(topSpread, 2)}) is no larger than the largest gap between the two training seeds of any configuration (${f(maxSeedGap, 2)}), so we do not claim that depth-stratified multi-teacher alignment, or CATS, improves on single-teacher alignment that is simply switched off early.` },
  { p: `Every alignment method raises precision (${f(F("r1_baseline", "precision_train"), 3)} for the vanilla DiT, ${f(F("r2_repa", "precision_train"), 3)}–${f(F("r4_irepa", "precision_train"), 3)} with alignment) and Inception Score, while recall stays within a few hundredths across all methods: alignment mainly improves sample fidelity, not diversity. It also costs throughput. The three projection heads and three target streams of LARA-DiT reduce training speed to ${its("r5_lara")} it/s (${its("r6_lara_cats")} with CATS), against ${its("r2_repa")} for REPA and ${its("r1_baseline")} for the vanilla DiT. The overhead of CATS itself is small (about ${f((1 - Number(its("r6_lara_cats")) / Number(its("r5_lara"))) * 100, 0)}%).` },
  ...(hasR9 ? [{ p: `**Combining CATS with the iREPA-style projector.** Because the iREPA-style projector was the strongest single change, we trained one further configuration: LARA-DiT + CATS with that projector and target normalisation on every tier (one training seed, last row of Table 4). It reaches FID-train ${f(F42(R9), 2)} and ${r9verdict}.` }] : []),
  { h2: "6.2 Convergence" },
  { table: {
    caption: "Table 5. FID-train during training (5,000 samples, sampling seed 0; averaged over the training seeds available).",
    widths: [3038, 1650, 1650, 1650, 1650],
    header: ["Method", ...(snapSteps.length ? snapSteps.map((s) => `${s / 1000}K`) : ["S/4", "S/2", "3S/4", "S"])],
    rows: RUNS.map((r) => [NAME[r], ...(snapSteps.length ? snapSteps.map((s) => snap(r, s, "fid_train50k")) : [P("—"), P("—"), P("—"), P("—")])]),
  } },
  { fig: { path: "figs/fig_convergence.png", width: 600, caption: "Fig. 4. FID-train and recall during training." } },
  { p: `The iREPA-style projector leads at every checkpoint (${f(S("r4_irepa", 50000))} at 50K steps against ${f(S("r2_repa", 50000))} for REPA and ${f(S("r1_baseline", 50000))} for the vanilla DiT). Stopping alignment at 20K steps costs the HASTE-style run nothing measurable at 50K (${f(S("r3_haste", 50000))} versus ${f(S("r2_repa", 50000))} for REPA). It then pulls further ahead (${f(S("r3_haste", 200000))} versus ${f(S("r2_repa", 200000))} at 200K). This matches HASTE’s observation that alignment helps early and constrains later [@wang2025haste]. LARA-DiT and LARA-DiT + CATS, whose weights decay exponentially, track the HASTE-style run closely (${f(S("r5_lara", 200000))} and ${f(S("r6_lara_cats", 200000))} at 200K). On training seed 42, LARA-DiT + CATS was ahead of every REPA-projector method at 50K steps, but this did not repeat on seed 43, so we do not claim faster convergence from CATS.` },
  { h2: "6.3 What CATS does" },
  { fig: { path: "figs/fig_cats.png", width: 640, caption: "Fig. 5. CATS dynamics in LARA-DiT + CATS: running gradient cosine ĉ_k, gate g_k and the resulting effective weight, compared with the fixed schedule of LARA-DiT." } },
  { p: `In LARA-DiT + CATS the early tier was ${catsOff("early")}, the middle tier ${catsOff("mid")} and the deep tier ${catsOff("deep")}. The same holds for training seed 43${anyOff ? ", except where noted" : ""}. For the early (DINOv2) and middle (CLIP) tiers, the running cosine ĉ_k stays within a few thousandths of zero, so their gates remain at 1 (mean after 20K steps: ${f(catsMean("early", "gate"), 2)} and ${f(catsMean("mid", "gate"), 2)}) and CATS leaves the fixed schedule unchanged. The deep (MAE) tier behaves differently in both seeds. Its ĉ_k becomes negative within the first few thousand steps and settles near ${f(catsMean("deep", "ema"), 3)}, which is half-way to the switch-off threshold −m = −0.1. Its gate therefore settles near ${f(catsMean("deep", "gate"), 2)}. In practice CATS acted as a reproducible, data-driven down-weighting of the MAE tier, not as a switch. That is consistent with the pilot study’s indication that deep-tier alignment is where conflict arises. The effect on quality is small: LARA-DiT + CATS and LARA-DiT differ by ${f(Math.abs(F("r5_lara") - F("r6_lara_cats")), 2)} FID, within training-seed variation.` },
  { h2: "6.4 Gradient conflict across methods" },
  { fig: { path: "figs/fig_gradcos.png", width: 640, caption: "Fig. 6. Cosine between each tier’s weighted alignment gradient and the denoising gradient on all DiT weights, measured every 1,000 steps." } },
  { p: "Measured on all DiT weights rather than at the tier’s representation, the cosine between alignment and denoising gradients is small and mostly positive for every tier of REPA, LARA-DiT and LARA-DiT + CATS. Typical values are about 0.01–0.15, with no systematic turn towards conflict over training. Individual measurements occasionally dip below zero, more often late in training, but never persistently. The weak conflict that CATS detects in the deep tier is therefore local to that tier’s hidden states: summed over all parameters, the two objectives are close to orthogonal. Where conflict is measured matters, and a whole-network criterion would not have changed the schedule at all." },
  { h2: "6.5 How informative is each teacher?" },
  { table: {
    caption: "Table 6. Diagnostics of the cached teacher targets (5,000 random training images). Pairwise cosine: mean similarity between different images (high = targets look alike). Effective rank of the centred features. Centroid accuracy: nearest-class-centroid accuracy. Token rows use the mean of the 64 patch tokens.",
    widths: [2900, 2246, 2246, 2246],
    header: ["Target", "Pairwise cosine", "Effective rank", "Centroid acc."],
    rows: ["dinov2", "clip", "mae"].flatMap((t) => [
      [`${t.toUpperCase()} pooled`, td(`${t}_global`, "mean_pairwise_cos"), td(`${t}_global`, "effective_rank", 1), td(`${t}_global`, "centroid_acc")],
      [`${t.toUpperCase()} tokens (mean)`, td(`${t}_tokens_mean`, "mean_pairwise_cos"), td(`${t}_tokens_mean`, "effective_rank", 1), td(`${t}_tokens_mean`, "centroid_acc")],
    ]),
  } },
  { p: `The diagnostics support the pilot-study hypothesis. Pooled CLIP and MAE targets are far more alike across images than DINOv2 targets (mean pairwise cosine ${td("clip_global", "mean_pairwise_cos")} and ${td("mae_global", "mean_pairwise_cos")} versus ${td("dinov2_global", "mean_pairwise_cos")}). The gap persists at the token level (${td("clip_tokens_mean", "mean_pairwise_cos")} and ${td("mae_tokens_mean", "mean_pairwise_cos")} versus ${td("dinov2_tokens_mean", "mean_pairwise_cos")}). DINOv2 targets are also the most class-informative (centroid accuracy ${td("dinov2_tokens_mean", "centroid_acc")} versus ${td("clip_tokens_mean", "centroid_acc")} for CLIP and ${td("mae_tokens_mean", "centroid_acc")} for MAE) and have the highest effective rank. MAE targets carry little class information and have the lowest rank (${td("mae_tokens_mean", "effective_rank", 1)}). The deep tier, where generation is most semantic, therefore receives the least semantic teacher. This is consistent both with CATS down-weighting that tier and with multi-teacher stratification failing to beat a well-scheduled single DINOv2 teacher.` },

  ...(fs.existsSync(path.join(__dirname, "figs", "fig_samples.png")) ? [
  { h2: "6.6 Qualitative samples" },
  { fig: { path: "figs/fig_samples.png", width: 600, caption: `Fig. 7. Uncurated samples from the final EMA weights of each training-seed-42 model (250-step DDPM, guidance 1.5). Columns are ImageNet classes 3, 15, 27, …, 87, chosen at a fixed interval rather than selected; every row uses the identical noise stream (sampling seed 0), so differences between rows are due to the model alone.` } },
  { p: "Because all models share the noise stream, samples in a column share their global layout, and the methods differ mainly in object detail and texture. Every model produces recognisable instances of most classes. The thin, low-contrast nematode class is poorly rendered by all of them. At this sample size the visual differences between the aligned methods are subtle, which agrees with their close FID values; the quantitative metrics in Table 4, not this figure, are the basis for our comparisons." },
  ] : []),

  // ------------------------------------------------------------------ 7
  { h1: "7. Discussion" },
  { p: `**Multi-teacher stratification.** Under identical settings, LARA-DiT improves on REPA by about ${f(F("r2_repa") - F("r5_lara"), 0)} FID. The HASTE-style run, which uses REPA’s single DINOv2 teacher and simply stops alignment at 20K steps, gains ${f(F("r2_repa") - F("r3_haste"))} FID. Its two training seeds differ by ${f(seedGap("r3_haste"), 2)} FID, so the remaining gap to LARA-DiT is within training noise. Most of LARA-DiT’s gain over REPA is therefore explained by relaxing alignment over training. Using several teachers at several depths adds at most a small further improvement that two seeds cannot resolve. Table 6 suggests why: the CLIP and MAE targets assigned to the middle and deep tiers are less discriminative than DINOv2’s.` },
  { p: "**CATS.** CATS behaved as the conflict hypothesis predicts in one respect: the only tier with persistent negative gradient agreement was the deep tier, and CATS halved its weight in both training seeds. However, the conflict was mild, no tier crossed the switch-off threshold, and the resulting change in final quality was within seed noise. A per-tier, conflict-driven schedule is cheap and reproducible, but in this setting the exponential decay already shared by LARA-DiT leaves it little to correct. Settings with stronger conflict—longer training, larger models or constant alignment weights—are where it could matter, and testing that is future work." },
  { p: `**Relation to HASTE and iREPA.** Our results reproduce, at small scale, both published observations: always-on alignment is overtaken by alignment that is switched off [@wang2025haste], and preserving spatial structure in the projector and target matters more than which global semantics are aligned [@singh2025irepa]. The iREPA-style change, a different projector and target normalisation on a single teacher, gave the largest gain in the study (${f(F("r2_repa") - F("r4_irepa"), 1)} FID over REPA). ${hasR9 ? `A single-seed run combining that projector with LARA-DiT + CATS reached ${f(F42(R9), 2)}, against ${f(F42("r4_irepa"), 2)} for the projector alone with the same seed (Section 6.1).` :"Combining that projector with CATS was planned but not run within the compute allocation."}` },
  { p: "Placed against prior work, our setting differs from published benchmarks in scale (DiT-B/4 on 130,000 images) and protocol, so we compare methods only within this study. Published ImageNet-1K results are summarised in Table 7 for context." },
  { table: {
    caption: "Table 7. Published results of the compared and closely related methods (as reported by their authors; ImageNet-1K 256×256). Context only: settings differ substantially from ours.",
    widths: [2100, 2500, 2600, 2438],
    header: ["Method", "Setting", "Reported result", "Note"],
    rows: [
      ["REPA [@yu2025repa]", "SiT-XL/2, DINOv2-B, 4M iters", "FID 5.9 (no CFG); 1.42 with CFG + interval", "Vanilla SiT-XL/2: 8.3 at 7M iters"],
      ["REPA encoder ablation [@yu2025repa]", "SiT-L/2, 400K iters, no CFG", "DINOv2-B 9.7; CLIP-L 11.0; MAE-L 12.5", "Vanilla 18.8"],
      ["HASTE [@wang2025haste]", "SiT-XL/2, stop at 250K", "FID 5.31 (no CFG) at 500K iters", "Always-on alignment: 8.1 at 500K"],
      ["iREPA [@singh2025irepa]", "Several SiT sizes, 27 encoders", "Consistent gains over REPA", "Spatial structure > global semantics"],
      ["SARA [@chen2025sara]", "ImageNet 256×256", "FID 1.36", "≈2× faster than REPA"],
      ["REG [@wu2025reg]", "SiT-XL/2", "63× faster than SiT-XL/2", "As claimed by the authors"],
    ] } },

  // ------------------------------------------------------------------ 8
  { h1: "8. Limitations" },
  { bullets: [
    allTwoSeeds ? "**Two training seeds per configuration.** Two seeds give a first estimate of training variance but not a reliable confidence interval; small differences should be read with that in mind." : "**Training seeds.** Some configurations have a single training seed; their ± reflects sampling variation only and understates the true uncertainty.",
    "**Scale.** DiT-B/4 on ImageNet-100 at 256×256, trained for a compute-limited number of steps. Behaviour at SiT-XL scale or on full ImageNet is untested.",
    "**Re-implementations.** HASTE-style omits attention distillation; iREPA-style follows the published projector and normalisation but not every detail of the original code. Both are labelled as “-style”.",
    "**Untuned hyperparameters.** CATS’s N, β, m and P, the tier boundaries and the decay rates were fixed a priori. With m = 0.1 the switch-off rule never fired; a smaller margin, or CATS on a constant-weight schedule, may behave differently.",
    hasR9 ? "**Single seed for the combined configuration.** LARA-DiT + CATS with the iREPA-style projector was trained with one seed only; CATS applied to REPA alone was not run." : "**Not run.** LARA-DiT + CATS with the iREPA-style projector, and CATS applied to REPA alone, were planned but dropped to fit the compute allocation.",
    "**Single sampling configuration.** All models are class-conditional and sampled with one guidance scale (1.5) and one sampler (250-step DDPM); rankings under other guidance scales or samplers were not measured, and no qualitative or human evaluation was performed.",
    "**Evaluation.** FID and IS are computed with sample sizes and an Inception implementation that suit relative comparison within this study only.",
  ] },
  { h1: "9. Conclusion" },
  { p: `We introduced Conflict-Aware Tier Scheduling, which turns the agreement between each tier’s alignment gradient and the denoising gradient into a per-tier alignment schedule, and evaluated it with depth-stratified multi-teacher alignment against faithful re-implementations of REPA, a HASTE-style stop and an iREPA-style projector under identical settings. Alignment of any kind helps substantially on DiT-B/4 and ImageNet-100, and relaxing it over training is worth about ${f(F("r2_repa") - F("r6_lara_cats"), 0)} FID over always-on REPA. The largest gain comes from the iREPA-style spatial projector. Neither multi-teacher stratification nor CATS improves on a well-scheduled single teacher beyond training-seed noise. CATS reliably identifies the deep MAE tier as the one in mild conflict and halves its weight, which shows that per-tier gradient agreement is a usable and inexpensive signal. Whether acting on that signal improves quality in regimes with stronger conflict remains open.` },

  { h1nonum: "Broader Impact" },
  { p: "This work studies training efficiency for class-conditional image generators on a public research dataset. Cheaper training lowers the cost of building generative models, which benefits research groups with limited compute but equally lowers the cost of misuse, such as producing misleading imagery. Our models are small, trained on 100 ImageNet classes, and not suitable for photorealistic synthesis of people; we release code and logs, not a deployable generator. Generated samples inherit the biases of ImageNet." },
  { h1nonum: "Reproducibility Statement" },
  { p: `Code, configurations, training logs, evaluation manifests (seeds, checkpoint SHA-256, sampler settings) and the scripts that produce every table and figure are available at https://github.com/AtishayKashyap/LARA-DiT-CATS under the MIT licence. Every number in Tables 3–6, Figures 3–6 and the text of Sections 6–7 is generated from the released result bundle rather than typed by hand. Training the ${RUNS.reduce((a, r) => a + nTrainSeeds(r), 0)} runs reported in Section 6 took about ${f(totalGpuH, 0)} GPU-hours on one H100 MIG 3g.40gb slice (${f(gpuH("r1_baseline"), 1)}–${f(Math.max(...RUNS.map(gpuH)), 1)} hours per run), excluding evaluation.` },
  { h1nonum: "Acknowledgements" },
  { p: "I thank my supervisor, Dr. Rahul Nijhawan, for guidance and feedback throughout this work, and the Department of Computer Science and Engineering, Thapar Institute of Engineering and Technology, for access to the GPU computing facility on which all experiments were run." },
  ],

  appendix: [
  { h1nonum: "Appendix A. Evaluation Audit of the Pilot Study" },
  { p: "The pilot study’s evaluation seeded a random generator but did not pass it to the sampler, which therefore drew unseeded, unrecorded noise; its metric files also lacked sampler settings and checkpoint hashes. Both defects are fixed in the pipeline used for Sections 5–6: one seeded generator drives every random draw of the sampler (verified by unit tests), and every result records its seed, checkpoint hash, sampler and settings." },
  { h1nonum: "Appendix B. Implementation of CATS" },
  { p: "CATS keeps, per tier, the running cosine ĉ_k, a counter of consecutive measurements below −m and an active flag; this state is saved in every resumable checkpoint. Tiers that are gated to zero but not yet switched off continue to compute their loss so that ĉ_k can recover. The implementation (src/training/losses.py, class CATS) is covered by unit tests that check the gate formula, the switch-off step on a constructed fully conflicting case, and checkpoint round-tripping." },
  ],
};
