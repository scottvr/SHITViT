# SHITViT: A Negative Result

**Heterogeneous evidence tokens for small Vision Transformers, tested and set aside**

December 2026. CIFAR-100, from scratch, on a small compute budget (about 33 paid Colab compute
units, about 30 T4-hours, about 200 training runs).

## Summary

We asked whether a small Vision Transformer (ViT) trained from scratch learns better from
limited data if fixed analytical filter responses (Sobel, Laplacian, Gabor, Gaussian, LoG) are
given to it as **their own tokens**, separately addressable by attention, rather than fused into
the ordinary patch tokens. They are not.

- **Separate filter tokens never beat the same filters fused per patch** (E03 vs E02): -1.0
  points at 10% data under weak augmentation (every seed), -0.6 under strong augmentation, -2.9
  at full data, at about 4x the compute. They learn faster early, then fall behind.
- **What helps a small-data ViT is a nonlinear convolutional stem**, which is already known
  [Xiao et al., 2021]. A learned 3-layer conv stem gave
  +8 points on the test set at 10% data. Fixed filter *energy* (mean |response| per patch)
  gave +4. Linear filter responses gave about +1.5, and random fixed filters did nearly as well.
- **The fused filter stems and the BatchNorm conv stem became fragile under noise and blur**
  (CIFAR-100-C): their gain shrank or reversed under corruption. We traced this to three causes:
  - the within-patch filter detail is where the damage enters the linear fused model (no fix
    tested beyond moving the evidence into global tokens);
  - shifts in overall feature level: fixed by per-image divisive normalisation;
  - BatchNorm's stale running statistics: fixed by re-estimating them on a batch of shifted
    images.

  Neither fix is new.
- Two models kept their whole clean gain under corruption: global filter-energy tokens (E14) and
  the divisively normalised energy stem (E02en). But no model that scores one image at a time
  had both the best clean accuracy (the BatchNorm conv stem) and E00-level robustness.

If you were about to try "filter responses (or wavelets, or gradients) as extra ViT tokens":
in this setting it costs sequence length and buys nothing over fusing the same evidence into the
patch embedding. A nonlinear stem does more, and its corruption robustness depends mostly on how
it normalises.

All readings were written into [`SHITViT.md`](SHITViT.md) and committed before each run.
That file is the full lab notebook. This report is the short version.

## 1. The question

A ViT patch embedding is a convolution with kernel size equal to stride. The idea under test was
that *what a token represents* is a design choice: an image could be tokenized into several kinds of
evidence at the same location (RGB, gradients, texture, structure), each kind its own token, so
attention can address them separately. The central hypothesis (H4) was that **separately
addressable evidence tokens beat the same evidence fused into one token per location.**
Merely beating a vanilla ViT would not count, because ordinary feature augmentation explains that.

Closest precedents: ChannelViT [Bao et al., 2024] (per-channel tokens), SatMAE (spectral-group
tokens), MultiMAE (modality tokens), XCiT and DaViT (channel-axis attention); links in
`SHITViT.md` §2 and §19.1. What we found untested was
*derived* filter evidence of an RGB image as separate token types, against the same evidence
fused, against random filters, from scratch.

## 2. Setup

| | |
|---|---|
| Data | CIFAR-100, 45k/5k stratified train/val split from the official training set, official test set held back; 10% subset (4,500 images) as the main low-data regime |
| Model | ViT, patch 4, D=192, 6 blocks, 6 heads, MLP 4x: 2.69M backbone parameters, identical in every variant |
| Filters | 9 fixed kernels on luminance, whole-image convolution with reflect padding, zero-DC except the Gaussian, unit L2 norm, per-channel standardisation fitted on the training subset |
| Weak recipe | reflect-padded crop + flip; 10% data: 2,500 steps; 100% data: 30 epochs |
| Strong recipe | weak + colour jitter, mixup 0.8, stochastic depth 0.1; 10% data: 10,530 steps |
| Seeds | 3 per arm (6 for the E00/E02 strong contrast); same seed means same split, initialisation, batch order and augmentation, so differences are paired |
| Robustness | CIFAR-100-C, 15 standard corruptions x 5 severities (plus 4 extra), on strong-recipe models (seeds 3-5) |
| Hardware | Colab T4, FP16 with gradient scaling, whole pipeline on the GPU |

Before screening we measured E00's seed-to-seed SD: 0.1-0.2 points at the main budgets, 0.7 in
the undertrained 30-epoch/10% protocol. The bar for "worth pursuing" (§15 of the proposal) was
+2 points over the strongest relevant control at low data.

Main variants (all others in [`SHITViT.md`](SHITViT.md) §19 and `shitvit/variants.py`):

| ID | Tokens | What it is |
|---|---:|---|
| E00 | 64 | Plain ViT, RGB patches |
| E02 | 64 | RGB + 9 filter responses fused per patch, one linear projection |
| E03 | 256 | RGB tokens + 3 filter-group tokens per patch, each with its own type embedding (the hypothesis) |
| E04 | 256 | E03 with frozen random filters (matched support and norm) |
| E05, E09 | 256 | More tokens, no new evidence: extra RGB projections; 2x2 patches |
| E02e | 64 | RGB + each filter's patch mean and **mean absolute response** fused per patch |
| E02en | 64 | E02e with each patch's energy divided by the image's mean energy (divisive normalisation) |
| E14 | 73 | E00 + 9 global tokens, one per filter map (8x8-pooled mean and mean absolute response) |
| E07c | 64 | Learned 3-layer conv stem (3x3 convs, BatchNorm, ReLU) instead of the patch projection |
| E07ci | 64 | E07c with InstanceNorm instead of BatchNorm |

## 3. Result 1: separate tokens do not beat fused ones

Validation top-1 at 10% data, mean of 3 seeds (paired differences per seed in `SHITViT.md`).
Strong-recipe column: seeds 0-2, the original strong arm (§19.11); §4 and §5 use seeds 3-5.

| | Weak, 2,500 steps | Strong, 10,530 steps |
|---|---:|---:|
| E00 baseline | 22.31 | 31.57 |
| E02 fused filters | **24.90** | **32.81** |
| E03 separate filter tokens | 23.93 | 32.19 |
| E04 separate random filters | 23.86 | |
| E05 extra RGB tokens | 20.65 | |
| E09 2x2 patches | 20.11 | |

- **H4 not supported.** E03 - E02 = -0.97 (weak, every seed negative) and -0.62 (strong, mixed
  signs), and -2.9 at 100% data, at about 4x the compute. Separate tokens lead only early in
  training (and in the undertrained 1,050-step protocol, +0.7), then overfit sooner
  ([fig. 1](figures/fig1_curves.png)).
- **More tokens without new evidence hurt** (E05, E09 below E00 everywhere), so length alone is not
  a hidden benefit.
- **Fused filters help a little.** E02 - E00 is +2.6 (weak) and, under the strong recipe, +1.24
  over seeds 0-2 and +1.47 over seeds 0-5 (every seed positive): short of the +2 bar.
- **Analytical vs random filters barely matter in linear form** (E03 vs E04: +0.07; fused random
  filters give about 70% of E02's gain).
- **Receptive field is not the explanation.** RGB tokens that see the same 10x10 window as the
  filters (E00o) do not gain.

![Paired differences against E00](figures/fig2_paired.png)

## 4. Result 2: what does help is a nonlinear stem

Following the gains through controls (§19.16-19.21) led away from tokenization:

| Validation top-1, 10% data | Weak (seeds 0-2) | Strong (seeds 3-5) | Clean test (strong, seeds 3-5) |
|---|---:|---:|---:|
| E00 | 22.31 | 31.71 | 31.91 |
| E02 linear filter responses, fused | 24.90 | 33.41 | 33.21 |
| E14 global filter-energy tokens | 26.87 | 34.36 | 34.65 |
| E02e filter energy, fused | 28.01 | 36.12 | 35.90 |
| E07c learned conv stem | **29.29** | **39.73** | **39.98** |

- The useful evidence is **local high-frequency energy**, as a nonlinear statistic
  (mean |response| per patch). Remove it (E14 with means only, E14m) and the gain disappears.
  Linear responses (E02) give 39-45% of it.
- In energy form the **analytical filters matter**: random-filter energy (E02er) is 4.5 points
  below E02e, and trainable filters (E02et) 1.4-2.8 below.
- E02e is a fixed convolution, an absolute value and a 4x4 average pool: essentially first-order
  scattering coefficients (Oyallon et al., 2017, showed the same small-data benefit for CNNs).
  **A learned conv stem beats it by 1.3 (weak) and 3.6 (strong)**, reproducing Early
  Convolutions at CIFAR scale.
- At 100% data most gains shrink: E02e keeps +2.9 over E00, E14 +0.4, E03 -1.8.

![Validation curves](figures/fig1_curves.png)

In fig. 1's strong panel, E00 and E02 average six seeds (0-5), E03 seeds 0-2 and the rest seeds
3-5; the legend gives n.

## 5. Result 3: the robustness dissection

The corruption test was meant to check H2 (heterogeneous tokens improve robustness). It became
the most informative part of the study. On CIFAR-100-C, "beyond clean" means a model's corruption
gain over E00 minus its clean gain: 0 means it keeps its clean advantage, negative means
corruption takes some of it away.

| Strong recipe, seeds 3-5 | Clean test | Mean corruption | Beyond clean |
|---|---:|---:|---:|
| E00 | 31.91 | 26.11 | |
| E02 linear filters, fused | 33.21 | 24.63 | -2.8 |
| E02e filter energy, fused | 35.90 | 26.01 | -4.1 |
| E14 same energy, 9 global tokens | 34.65 | 28.86 | +0.0 |
| **E02en** energy / image mean energy | 36.94 | **31.04** | **-0.1** |
| E07c conv stem, BatchNorm | **39.98** | 29.18 | -5.0 |
| E07ci conv stem, InstanceNorm | 36.97 | 30.64 | -0.5 |
| E07c with test-batch BN statistics* | 40.50 | 34.89 | +0.2 |

\* BatchNorm statistics re-estimated on each batch of 2,000 images of one corruption and severity:
test-time adaptation, not a model scoring one image at a time.

Three mechanisms, each isolated with a no-training intervention on saved weights:

1. **Per-pixel filter detail (E02): where the damage enters, not a fix.** A channel-swap test fed
   E02 clean RGB with corrupted filter channels, and the reverse. All the damage enters through
   the filter path, and within it through the within-patch detail, not the patch means. E02
   depends heavily on that detail even on clean images (removing it costs 23 points). Pooling the
   detail into an energy statistic per patch (E02e) did not help; it made the model more fragile.
2. **Energy level (E02e).** Rescaling each corrupted image's energy to the clean image's level
   recovers 75% of the noise-and-blur damage. Dividing by the image's mean energy during training
   (E02en) removes the fragility at no clean cost under the strong recipe. This is divisive
   normalisation, a textbook model of gain control in sensory neurons [Carandini and Heeger,
   2012]. E02en is the most robust single-image model of the study.
3. **BatchNorm running statistics (E07c).** Removing BatchNorm from the stem in any of three
   ways (none, InstanceNorm, divisive) removes most of the fragility and about half the clean
   gain. Keeping the trained BatchNorm weights but using the test batch's statistics keeps
   *both*: 40.5 clean, 34.9 under corruption. Using each single image's statistics instead breaks
   the model (22.2 clean). So E07c's fragility is BatchNorm statistics going stale under the
   shift, and the known remedy (test-time BN adaptation [Schneider et al., 2020; Nado et al.,
   2020]) needs batches that share the shift.

One observation remains unexplained: the same energy numbers are robust as 9 global tokens (E14)
and fragile fused into every patch (E02e). A quick prior-art check suggests the likely answer is
already folklore (pooled global descriptors are known to be more noise-stable than local ones,
and ViT patch embeddings are a known entry point for corruption), so we stopped there.

![Clean vs corrupted accuracy](figures/fig3_clean_vs_corrupt.png)

![Per-corruption profile](figures/fig4_profile.png)

## 6. What is known and what, if anything, is not

| Finding | Status |
|---|---|
| Separate evidence tokens do not beat fused ones, for derived filter evidence, under controls | **Not found in prior work**: a negative result |
| Fused fixed filters / filter energy help a from-scratch ViT at low data; random filters help when linear | Consistent with scattering hybrids [Oyallon et al., 2017] |
| A learned conv stem helps small-data ViTs more | Known [Xiao et al., 2021] |
| Divisive normalisation removes level-shift fragility | Known as a principle [Carandini and Heeger, 2012]; local response normalisation in early CNNs |
| BatchNorm's stale statistics cause corruption fragility; test-batch statistics fix it | Known [Schneider et al., 2020; Nado et al., 2020] |
| Global pooled evidence is more robust than per-patch evidence | Most likely folklore; not pursued |

Prior-art searches were run on 2026-12-07 and again on 2026-12-19 for 2025-26 work. They were
not exhaustive. The nearest recent work we found combines filters and ViTs differently: a
learnable Gabor filter inside a ViT trained on ImageNet [FViT], and gradient features fused into
superpixel tokens [SPiT]. Neither compares separate against fused evidence tokens.

## 7. Limitations

- One dataset (CIFAR-100, 32x32), mostly at 10% data; one data split (split-to-split variance was
  never measured); 3 seeds per arm.
- One fixed design per variant and no per-variant tuning; the 10% step budgets were chosen from
  the baseline's curve before other variants ran.
- Corruption results come from strong-recipe seeds 3-5 only. No noise or blur augmentation was
  used, and that is exactly where the fragile models fail.
- Untested arms of the original plan: identity and attention-mask ablations (E06, E08, H5-H7),
  learned or pretrained evidence (E10-E12), larger images.

## 8. For anyone heading down the same path

- Do not add filter, wavelet or gradient responses as extra token sets expecting attention to
  exploit addressability. Fuse them into the patch embedding first; if that does not help, more
  tokens will not either.
- If the goal is low-data accuracy, use a nonlinear conv stem. If the goal is also robustness,
  choose the stem's normalisation deliberately: BatchNorm's running statistics are the weak point.
- Test against random filters, same-length controls and a learned stem before crediting
  analytical filters.

## 9. Reproducing

- Code: `shitvit/` (tokenizers, model, training, corruption and intervention tests), with
  65 unit tests (`python -m pytest`).
- Model weights are not in the repository (gitignored for size), so the corruption and
  intervention results need the strong-recipe runs retrained with `--save-weights` first.
- Every result set lives under `results/colab/<date>-<tag>/`: per-step metrics, per-example
  predictions, environment file, code commit. Each was produced by the job file in `jobs/`.
  The analysis script behind each section is in `scripts/archive/`.
- Figures: `python scripts/figures.py` (needs matplotlib: `pip install -e .[figures]`).
- Cost of every session: [`docs/colab-ledger.md`](docs/colab-ledger.md).
- The Colab driver the jobs used (session handling, bundling, polling, ledger) is not in this
  repository.

## References

- [Bao et al., 2024] Channel Vision Transformers (ChannelViT), ICLR 2024. https://arxiv.org/abs/2309.16108
- [Carandini and Heeger, 2012] Normalization as a canonical neural computation. Nature Reviews
  Neuroscience 13, 51-62. https://doi.org/10.1038/nrn3136
- [FViT] A Focal Vision Transformer with Gabor Filter. https://arxiv.org/abs/2402.11303
- [Nado et al., 2020] Evaluating prediction-time batch normalization for robustness under
  covariate shift. https://arxiv.org/abs/2006.10963
- [Oyallon et al., 2017] Scaling the Scattering Transform: Deep Hybrid Networks, ICCV 2017.
  https://arxiv.org/abs/1703.08961
- [Schneider et al., 2020] Improving robustness against common corruptions by covariate shift
  adaptation, NeurIPS 2020. https://arxiv.org/abs/2006.16971
- [SPiT] A Spitting Image: Modular Superpixel Tokenization in Vision Transformers.
  https://arxiv.org/abs/2408.07680
- [Xiao et al., 2021] Early Convolutions Help Transformers See Better, NeurIPS 2021.
  https://arxiv.org/abs/2106.14881

## Acknowledgements

The experiments were designed, run and analysed with Claude Code (Anthropic) acting as the coding
and analysis agent. The project owner set the direction and made every go/no-go decision.
`SHITViT.md` §1-18 is the original proposal; §19 records each step as it happened, including
mistakes and corrections.
