# SHITViT

## Speculative Heterogeneous Input Tokenization for Vision Transformers

**Status:** Research proposal / exploratory plausibility study  
**Date:** 2026-12-07  
**Publication-facing working title:** HETViT - Heterogeneous Evidence Tokenization for Vision Transformers

> An investigation into whether feeding a Vision Transformer different kinds of SHIT improves its ability to see.

## 1. Motivation and background

The original question was whether convolutional kernels, or their responses, could be used in place of or in conjunction with the spatial image patches presented to a Vision Transformer (ViT). 
The discussion separated several ideas that initially appeared to be one:

1. Replace raw patch embeddings with convolutionally extracted features.
2. Maintain parallel convolutional and Transformer representations.
3. Present convolutional responses as independently addressable tokens alongside spatial tokens.
4. Tokenize entire feature maps along the feature axis rather than exclusively along the spatial axis.
5. Potentially represent the kernels themselves, rather than merely their responses, as entities participating in attention.

The first two have extensive precedents. The third and fourth are the principal experimental interests here. The fifth remains an exploratory idea, not yet an operationally defined hypothesis.

The broader premise is that rectangular patchification is an engineering choice, not a fundamental constraint on the semantics of visual tokens. A Transformer might benefit from being able to independently address different kinds of evidence about the same image.

A conventional ViT patch projection is itself equivalent to a convolution with kernel size and stride equal to the patch size, assuming a shared linear projection. The proposed distinction is therefore not simply convolution versus attention, but what information is represented by each token and what interactions attention can express directly.

Prior-art check (requested in the original draft): see §19.1. The closest published work (ChannelViT, SatMAE, MultiMAE) narrows the novelty claim but does not make the study redundant.

### Context: modern discriminative computer vision

| Direction | Representative work | Relevance |
|---|---|---|
| Vision Transformers | ViT, DeiT, Swin | Attention-based visual representation |
| Modern CNNs | ConvNeXt | Architectural and training improvements can make convolution competitive |
| Self-supervised learning | DINO, DINOv2, DINOv3 | Transferable semantic and dense visual features |
| Image-language alignment | CLIP, SigLIP 2 | Open-vocabulary recognition through embedding similarity |
| Promptable segmentation | SAM family | General-purpose spatial perception |
| State-space models | Vision Mamba, VMamba, MambaVision | Alternative sequence mixing and hybrid architectures |
| Latent prediction | I-JEPA, V-JEPA | Prediction in representation space rather than pixel reconstruction |

These are context, not competing experimental arms. The immediate study concerns a small supervised ViT trained from scratch.

## 2. Related work and precedents

The following papers were identified in the preceding discussion. This is a starting bibliography, not an exhaustive novelty assessment.

| Work | Relevant contribution |
|---|---|
| [An Image is Worth 16x16 Words (2020)](https://arxiv.org/abs/2010.11929) | Conventional ViT baseline |
| [Early Convolutions Help Transformers See Better (2021)](https://arxiv.org/abs/2106.14881) | Replaces the patchification stem with small convolutions |
| [CvT: Introducing Convolutions to Vision Transformers (2021)](https://arxiv.org/abs/2103.15808) | Convolutional token embeddings and Q/K/V projections |
| [Conformer: Local Features Coupling Global Representations for Visual Recognition (2021)](https://arxiv.org/abs/2105.03889) | Parallel CNN and Transformer branches exchanging features |
| [XCiT: Cross-Covariance Image Transformers (2021)](https://arxiv.org/abs/2106.09681) | Attention over feature channels rather than spatial tokens |
| [A ConvNet for the 2020s (2022)](https://arxiv.org/abs/2201.03545) | Controlled modernization of a pure CNN |
| [Improving Vision Transformers to Learn Small-Size Dataset From Scratch](https://ieeexplore.ieee.org/document/9957006/) | Shifted patch tokenization and locality-aware attention |
| [Wavelet-Based Image Tokenizer for Vision Transformers (2024)](https://arxiv.org/abs/2405.18616) | Wavelet-based tokenization |
| [WAVECLIP (2025)](https://arxiv.org/abs/2509.21153) | Wavelet tokenization for CLIP |
| [Token Injection Transformer for Enhanced Fine-Grained Recognition (2026)](https://www.mdpi.com/2227-9717/14/3/492) | Gradient-derived tokens injected alongside image tokens |

The final entry is particularly relevant to the proposed heterogeneous representation. XCiT is particularly relevant to the orthogonal feature-axis variant, although its cross-covariance attention is not identical to constructing individual global feature-map tokens.

Additional reading for the broader CV catch-up:

- [DINO (2021)](https://arxiv.org/abs/2104.14294)
- [DINOv3 (2025)](https://arxiv.org/abs/2508.10104)
- [CLIP (2021)](https://arxiv.org/abs/2103.00020)
- [SigLIP 2 (2025)](https://arxiv.org/abs/2502.14786)
- [I-JEPA (2023)](https://arxiv.org/abs/2301.08243)
- [MambaVision (2025)](https://arxiv.org/abs/2407.08083)

## 3. Research question and hypotheses

Does augmenting conventional spatial patch tokens with independently addressable convolutional feature-response tokens improve the efficiency, generalization, or robustness of Vision Transformers?

- **H1:** Explicit convolutional feature tokens improve classification performance under limited training data.
- **H2:** Heterogeneous tokenization improves robustness against image corruption.
- **H3:** Meaningful analytical filter responses outperform frozen random projections of comparable dimensionality.
- **H4:** Independently addressable feature-response tokens offer benefits beyond incorporating the same responses into ordinary spatial embeddings.
- **H5:** Explicit kernel or feature-type identity improves heterogeneous token utility.
- **H6:** Training with evidence-group dropout makes heterogeneous models degrade gracefully when a group is removed or corrupted, unlike fused models, where missing evidence is out of distribution. (Analogous to ChannelViT's hierarchical channel sampling.)
- **H7:** Any gain from separate tokens depends on cross-type attention at the same location: restricting feature tokens to attend only within their own type (a block attention mask) should remove the advantage over E02. This is a cheap, causal check on the mechanism H4 proposes.
- **H8:** Heterogeneous models shift reliance toward edge and shape evidence, visible as a different per-corruption profile on CIFAR-100-C (for example less sensitivity to contrast and noise, possibly more to blur), not just a different mean.

H4 is the central hypothesis. Merely beating a vanilla ViT does not establish that heterogeneous tokenization is useful: conventional feature augmentation may explain the gain.

The expected advantage, if any, is an inductive bias that makes relevant relationships easier to learn. These deterministic transformations cannot introduce information absent from the original image.

## 4. Architectural alternatives

### A. Conventional spatial tokens

```text
Image -> RGB patches -> RGB projection -> spatial tokens -> Transformer
```

### B. Fused feature-augmented spatial tokens

```text
                       Image
                         |
              +----------+----------+
              |                     |
          RGB pixels           Kernel bank
              |                     |
          RGB patches          Feature patches
              |                     |
              +----------+----------+
                         |
                 Fuse by location
                         |
                  Spatial tokens
                         |
                    Transformer
```

One token per spatial patch contains RGB and filter evidence.

### C. Heterogeneous evidence tokens

```text
                         Image
                           |
          +----------------+----------------+
          |                |                |
      RGB patches     Fixed kernels    Learned kernels
          |                |                |
      RGB tokens     Response tokens   Feature tokens
          |                |                |
          +----------------+----------------+
                           |
                Concatenate token sequence
                           |
                    Self-attention
                           |
                    Representation
```

For the first experiment, omit learned kernels. Use RGB plus frozen analytical filters. No special attention mask or modified attention operator is initially required.

At a given spatial location, the distinction is:

```text
Fused:          [ RGB | gradient | texture | structure ] -> one token

Heterogeneous:  [ RGB ] [ gradient ] [ texture ] [ structure ]
                    |        |           |           |
                    +--------+-----------+-----------+
                             independently attendable
```

The two designs have access to the same input evidence, but differ in token-level addressability, embedding bottlenecks, and computation. These differences require explicit controls.

## 5. Tensor representation and token construction

For a batch of CIFAR images,

$$X \in \mathbb{R}^{B\times3\times32\times32}.$$

Apply nine frozen filters to luminance, obtaining

$$F \in \mathbb{R}^{B\times9\times32\times32}.$$

With patch side length $p=4$, the number of spatial locations is $S=(32/p)^2=64$.

For location $r$, construct the conventional RGB token:

$$t_r^{RGB}=E_{RGB}(X[r])+P_r+K_{RGB}.$$

For filter or filter group $k$:

$$t_{k,r}^{F}=E_k(F_k[r])+P_r+K_k.$$

- $E_k$: projection into the common embedding space of dimension $D$.
- $P_r$: spatial embedding shared by all evidence types at location $r$.
- $K_k$: learned evidence-type or kernel identity embedding.

For individual one-channel kernels, share the projection $E_F$ across kernels so that identity is separately controllable. For groups of unequal channel count, either use separate projections or pad to a common input size and share the projection. The latter makes the identity ablation cleaner, although the occupied input slots can still convey identity.

```text
[CLS]
[RGB:0,0]      [RGB:0,1]      ... [RGB:7,7]
[GRADIENT:0,0] [GRADIENT:0,1] ... [GRADIENT:7,7]
[TEXTURE:0,0]  [TEXTURE:0,1]  ... [TEXTURE:7,7]
[STRUCTURE:0,0][STRUCTURE:0,1]... [STRUCTURE:7,7]
```

Use only explicit spatial and type embeddings. Avoid a second learned sequence-index embedding, which would inadvertently encode type identity through token order.

For fused tokens, concatenate the same patch values prior to the projection:

$$t_r^{fused}=E_{fused}([X[r];F_1[r];\ldots;F_9[r]])+P_r.$$

Note that a single $D$-dimensional fused token may compress evidence more aggressively than four $D$-dimensional separate tokens. A capacity-matched fused baseline is desirable if the initial study shows a benefit.

## 6. Analytical kernel bank

Start with fixed filters to avoid confounding architectural effects with external pretraining.

| Group | Kernel | Size |
|---|---|---|
| Gradient | Sobel X | 3x3 |
| Gradient | Sobel Y | 3x3 |
| Gradient | Laplacian | 3x3 |
| Texture | Gabor 0 degrees | 7x7 |
| Texture | Gabor 45 degrees | 7x7 |
| Texture | Gabor 90 degrees | 7x7 |
| Texture | Gabor 135 degrees | 7x7 |
| Structure | Gaussian | 5x5 |
| Structure | Laplacian of Gaussian | 7x7 |

```text
Sobel X        Sobel Y        Laplacian

-1  0  1      -1 -2 -1        0  1  0
-2  0  2       0  0  0        1 -4  1
-1  0  1       1  2  1        0  1  0
```

Illustrative analytical definitions, sampled on centered integer grids:

$$G(x,y)=\exp[-(x^2+y^2)/(2\sigma^2)]$$

$$\operatorname{LoG}(x,y)=(x^2+y^2-2\sigma^2)\exp[-(x^2+y^2)/(2\sigma^2)]$$

$$g_\theta(x,y)=\exp[-(x^2+y^2)/7]\cos(1.8(x\cos\theta+y\sin\theta)).$$

Use $\sigma=1$ initially for Gaussian and LoG. The LoG expression omits an overall scaling constant, which is immaterial after norm normalization. These are provisional choices, not optimized filter parameters.

Implementation conventions:

- Compute luminance from RGB in a consistent input range, e.g. $Y=0.299R+0.587G+0.114B$ on RGB values in [0,1].
- Apply identical geometric augmentation to the source image before computing either RGB or filter tokens.
- Convolve over the entire image before patchification; do not introduce artificial patch boundaries.
- Use reflect padding, consistently across analytical and random controls.
- Retain signed floating-point responses.
- Zero-center derivative, LoG, and Gabor kernels to remove discrete DC leakage; retain Gaussian DC response.
- Normalize kernel norms consistently, e.g. unit L2 norm, with documented treatment of smoothing filters.
- If standardizing response channels, estimate mean and variance only from the relevant training subset and freeze them for evaluation. Do not use test statistics.
- For the random-kernel control, match support, norm, and DC response where feasible. Keep random kernels frozen and record their generation seed.

Gaussian smoothing is not independent new evidence; it is an intentionally different representation of the same image. Derivative filters may amplify noise, so robustness is an empirical question rather than an assumed property.

## 7. Computational implications

With $S$ spatial patches and $G$ additional feature types, including one CLS token,

$$N_0=S+1,\qquad N=(G+1)S+1.$$

For ordinary global self-attention, pair interactions per head scale as $N^2$.

| Patch size | Spatial patches | Extra types | Sequence length | Attention pairs/head | Relative to same-patch baseline |
|---|---:|---:|---:|---:|---:|
| 4x4 | 64 | 0 | 65 | 4,225 | 1.00x |
| 4x4 | 64 | 3 | 257 | 66,049 | 15.63x |
| 4x4 | 64 | 9 | 641 | 410,881 | 97.25x |
| 8x8 | 16 | 0 | 17 | 289 | 1.00x |
| 8x8 | 16 | 3 | 65 | 4,225 | 14.62x |
| 2x2 | 256 | 0 | 257 | 66,049 | 1.00x |
| 2x2 | 256 | 3 | 1025 | 1,050,625 | 15.91x |

These are pair counts, not total FLOPs or measured runtime. A rough per-block multiply-accumulate count with MLP expansion ratio 4 is

$$12ND^2+2N^2D,$$

ignoring normalization, biases, and other small operations. At $D=192$, moving from 65 to 257 tokens increases this estimate by roughly 4.58x, not 15.63x. Memory-efficient attention implementations can further change actual runtime and memory consumption.

Start with grouped feature tokens (RGB plus gradient, texture, structure). Reserve individual-kernel tokens for later runs. The 2x2 RGB-only baseline has exactly the same sequence length as grouped heterogeneous 4x4 tokens, providing a particularly useful compute control.

## 8. Experimental platform

| Parameter | Initial value |
|---|---|
| Framework | PyTorch |
| Dataset | CIFAR-100 |
| Image resolution | 32x32 |
| Patch size | 4x4 |
| Embedding dimension | 192 |
| Transformer blocks | 6 |
| Attention heads | 6 |
| Head dimension | 32 |
| MLP expansion ratio | 4 |
| Backbone parameters | Approximately 2.7M, excluding tokenizer/head |
| Optimizer | AdamW |
| Initial learning rate | 3e-4 |
| Weight decay | 0.05 |
| Schedule | Warmup + cosine decay |
| Batch size | 128, or matched effective batch via accumulation |
| Screening | 30 epochs, one seed |
| Confirmation | 100 epochs, at least three seeds |
| Precision | BF16 where supported, otherwise FP16 with gradient scaling |

These are starting hyperparameters, not tuned results. Use a consistent augmentation recipe (initially random crop with padding and horizontal flip), label smoothing policy, dropout, optimizer exclusions, warmup fraction, and checkpoint selection criterion. Avoid architecture-specific tuning in screening; use equal tuning budgets if tuning becomes necessary.

Tiny ImageNet at 64x64 is a possible follow-up where texture and multiscale features may be better resolved.

## 9. Experimental matrix

| ID | Configuration | Purpose |
|---|---|---|
| E00 | Vanilla ViT | Baseline |
| E01 | Fixed filters only | Utility of structural evidence |
| E02 | RGB + fixed filters fused by location | Same-evidence comparator |
| E03 | RGB + fixed filters, separate group tokens | Primary hypothesis |
| E04 | RGB + frozen random filters, separate group tokens | Meaningful-feature control |
| E05 | RGB + additional independently projected RGB tokens | Sequence-length control |
| E06 | E03 without type embeddings | Explicit identity ablation |
| E07 | RGB + learned convolutional stem | Conventional hybrid comparator |
| E08 | RGB + individual kernel tokens | Fine-grained evidence semantics |
| E09 | RGB-only ViT with 2x2 patches | Matched sequence length to E03 |

E05 should use separate learned projections, not identical repeated vectors. E04 should match kernel support and normalization. E06 removes explicit identity, not necessarily all implicit identity information: group-specific projections and response distributions may still reveal provenance. For a cleaner identity ablation, use shared projections with equal-sized inputs and no positional encoding based on sequence index.

Additional useful controls if E03 wins:

- Capacity-matched fused tokenizer/backbone, with actual parameter and compute counts reported.
- RGB-only overlapping patch embeddings to control for the larger receptive fields introduced by filters.
- Equal-step and equal-compute comparisons, in addition to equal-epoch comparisons.

Later experiments:

| ID | Configuration | Purpose |
|---|---|---|
| E10 | RGB + frozen pretrained VGG features | Learned prior knowledge |
| E11 | RGB + frozen randomly initialized VGG features | Pretraining control |
| E12 | RGB + fine-tuned VGG features | Trainable learned evidence |
| E13 | Mixed spatial granularity | Feature tokens at coarser resolutions |
| E14 | Global feature-map tokens | Orthogonal tokenization axis |
| E15 | Alternating spatial and feature-type attention | Structured attention |

VGG feature stages differ in resolution and channel count. Define alignment/pooling and projection policies explicitly before comparing E10-E12, and include a fused-channel counterpart to E10.

## 10. Data and sample efficiency

Reserve a stratified 5,000-image validation split from the official CIFAR-100 training set, leaving 45,000 training images. Preserve the official 10,000-image test set for confirmatory evaluation.

| Training fraction | Images |
|---|---:|
| 5% | 2,250 |
| 10% | 4,500 |
| 25% | 11,250 |
| 50% | 22,500 |
| 100% | 45,000 |

Use nested, stratified subsets with identical indices across architectures. Store the split manifests. Separate dataset/split seeds from model initialization and random-filter seeds.

The primary expectation is improved sample efficiency at low data availability, potentially diminishing as data becomes plentiful.

```text
Accuracy
  ^
  |                         __________ Heterogeneous
  |                   _____/__________ Conventional
  |             _____/   _/
  |        ____/      __/
  |    ___/       ___/
  | __/      ____/
  +------------------------------------> Training data
    5%  10%     25%       50%      100%
```

Illustration of a hypothesis only; no measurements exist yet.

Fixed epochs imply fewer optimizer steps on smaller subsets. That is appropriate for one learning-curve protocol, but it conflates dataset availability with optimization budget. Repeat promising low-data experiments with matched optimizer steps/examples seen, and report both protocols. Repeated exposure to a small subset is not equivalent to additional unique training examples.

## 11. Evaluation

| Metric | Purpose |
|---|---|
| Top-1 accuracy | Primary outcome |
| Top-5 accuracy | Broader recognition |
| Validation cross-entropy | Predictive quality |
| Accuracy vs. examples seen | Sample efficiency |
| Accuracy vs. cumulative training FLOPs/time | Compute efficiency |
| Time to target validation accuracy | Convergence |
| Peak VRAM | Resource consumption |
| Inference throughput and latency | Operational efficiency |
| Expected calibration error | Confidence reliability |
| Corruption accuracy by type/severity | Robustness |
| Per-class accuracy | Distribution of benefits |

Use [CIFAR-100-C](https://zenodo.org/records/3555552) for corruption evaluation. Interesting corruptions include Gaussian noise, motion blur, contrast, JPEG compression, and pixelation. Report clean accuracy and mean corruption accuracy across fixed corruption types and severities; do not tune on the corrupted test set.

Report per-seed results, means, standard deviations, and paired differences using matched split/seed schedules. Three seeds provide a preliminary estimate of variability, not strong statistical evidence. Use additional seeds for ambiguous or publication-facing results. For model comparisons, retain per-example predictions if feasible for paired analyses.

## 12. Attention diagnostics and interventions

Because tokens have explicit provenance, aggregate attention by source and destination type for each layer/head. For attention matrix $A$, define

$$M_{ab}=\frac{1}{|Q_a|}\sum_{i\in Q_a}\sum_{j\in K_b} A_{ij}.$$

This measures mean attention mass assigned by query type $a$ to key type $b$. To compare unequal key-group sizes, also report mean per-key attention $M_{ab}/|K_b|$, or enrichment relative to uniform attention $M_{ab}/(|K_b|/N)$. Treat CLS separately; excluding it from columns means remaining row sums may be less than one.

Example (synthetic values, not results):

| Query / Key | RGB | Gradient | Texture | Structure |
|---|---:|---:|---:|---:|
| RGB | .42 | .31 | .17 | .10 |
| Gradient | .28 | .25 | .15 | .32 |
| Texture | .16 | .32 | .40 | .12 |
| Structure | .33 | .41 | .09 | .17 |

Investigate head specialization, differences by layer, class, and corruption type. Attention weights alone are not reliable causal explanations.

Complement them with interventions:

- Mask or remove one evidence group at inference.
- Replace a group's responses with training-mean or shuffled responses, retaining its position/type metadata.
- Compare resulting performance with matched RGB-token interventions.
- Optionally train with token-group dropout to distinguish reliance on evidence from sensitivity to out-of-distribution missing tokens.

Collect attention on a separate diagnostic subset, rather than disabling optimized attention paths during the timing benchmark.

## 13. Notebook and implementation design

Keep the experiment modular while allowing a notebook to orchestrate everything.

```text
shitvit/
|-- notebooks/
|   `-- plausibility-study.ipynb
|-- src/
|   |-- kernels.py
|   |-- tokenizers.py
|   |-- model.py
|   |-- train.py
|   |-- evaluate.py
|   `-- attention.py
|-- configs/
|   |-- baseline.yaml
|   |-- fused.yaml
|   |-- heterogeneous.yaml
|   `-- random-control.yaml
|-- results/
|-- tests/
|-- requirements.txt
`-- README.md
```

A single self-contained notebook is also acceptable for the first smoke test. Extract modules once the interface settles.

```python
import torch
from torch import nn
from torch.nn import functional as F


class VisualTokenizer(nn.Module):
    def forward(self, x: torch.Tensor):
        """Return (tokens [B,N,D], positions [N,2], type_ids [N]).

        Tokens include any configured positional/type embeddings.
        CLS is appended by the backbone, not by the tokenizer.
        """
        raise NotImplementedError


def patchify(x, patch_size):
    return F.unfold(
        x, kernel_size=patch_size, stride=patch_size
    ).transpose(1, 2)
```

Illustrative heterogeneous tokenizer core (not standalone code):

```python
# images: [B, 3, H, W]
# responses: [B, K, H, W], computed on the whole image
# pos: [1, S, D]; type_embed: [K+1, D]
# feature_projection: shared Linear(p*p, D)

rgb_tokens = rgb_projection(patchify(images, p))
tokens = [rgb_tokens + pos + type_embed[0]]

for k in range(responses.shape[1]):
    response = responses[:, k:k+1]
    feature_tokens = feature_projection(patchify(response, p))
    tokens.append(feature_tokens + pos + type_embed[k+1])

sequence = torch.cat(tokens, dim=1)
```

For grouped tokens, concatenate the relevant filter responses along their channel axis before patchification and projection. Return explicit position and type IDs for diagnostics. Implement fused and RGB-only variants behind the same API.

The backbone should be indifferent to token provenance and sequence length. Use identical Transformer block implementations, normalization, pooling/classification heads, and initialization policies. For matched-seed experiments, initialize shared backbone weights identically, rather than allowing differing tokenizer initialization to advance the RNG before backbone initialization.

Recommended tests:

- Kernel responses to impulse, constant, horizontal/vertical edge, and sinusoidal inputs.
- Patch ordering and shared position IDs across groups.
- Correct sequence length and type IDs.
- No trainable parameters in frozen kernel banks (register buffers).
- Finite outputs and gradients in mixed precision.
- Overfit a small batch for every tokenizer variant.
- Identical input augmentation for RGB and response branches.
- Reproducible split manifests and resume behavior.

## 14. Compute budget and execution stages

Do not assume a particular Colab GPU or current credit consumption rate. Measure throughput, peak VRAM, and credit burn on the assigned hardware.

For uniform runs, estimated compute units are

$$U=\frac{M\,R\,E\,t}{3600}c,$$

where $M$ is the number of variants, $R$ seeds, $E$ epochs, $t$ measured seconds per epoch, and $c$ compute units per hour. For differing architectures or dataset sizes, sum individual estimates instead.

Example only: 5 variants, 3 seeds, 30 epochs, 60 seconds/epoch, 5 units/hour gives 7.5 GPU hours and 37.5 units, excluding overhead. These are illustrative inputs, not a Colab quote or performance estimate.

### Stage 0: Sanity checks

1. Visualize actual kernel responses on the same source image.
2. Validate tensor dimensions and trainability.
3. Overfit a small batch.
4. Benchmark a few hundred steps per variant.
5. Confirm the baseline learns on a real training subset.

### Stage 1: Screening

Run E00, E02, E03, E04, and E05 for 30 epochs at 10% and 100% data, initially one seed: 10 runs. Add E09 early if affordable; it matches E03's sequence length exactly.

Use validation results to choose confirmatory comparisons. Treat screening outcomes as exploratory, including any choices made after seeing them.

### Stage 2: Confirmation

Repeat the primary contrasts with at least three seeds and a longer training schedule (initially 100 epochs). Include E09, identity ablations, and corruption evaluation. Compare both fixed-epoch and compute-matched protocols. Evaluate the official test set only after the comparison protocol is fixed.

Checkpoint model, optimizer, scheduler, AMP scaler if used, epoch/step, config, and RNG states. Persist split indices, kernel definitions, software versions, GPU type, code revision, and incremental JSONL/CSV metrics to durable storage. Do not depend on the Colab runtime filesystem surviving.

## 15. Interpretation and go/no-go criteria

| Observation | Interpretation |
|---|---|
| E03 beats E00 but not E02 | Feature augmentation helps; separate tokens have no demonstrated incremental advantage |
| E03 beats E02 and E05 | Evidence consistent with independent addressability; remaining compute/capacity confounds require E09 and matched-budget tests |
| E03 beats E04 | Analytical kernel structure may contribute |
| E04 also beats E00 | Extra projections, locality, or token capacity may contribute |
| E03 improves mainly at low data fractions | Consistent with useful inductive bias |
| E03 improves corruption but not clean accuracy | Potential robustness advantage |
| E03 wins at equal epochs but loses at equal compute | Representation may help, but efficiency claim unsupported |
| No reliable improvement | Negative result constraining the hypothesis |

Provisional practical threshold: a reproducible improvement of two percentage points over the strongest relevant control in the limited-data regime warrants further investigation. This is a proposed effect-size threshold, not a statistical significance criterion.

The major caveat is that independent feature tokens increase sequence length, activation capacity, and computational cost. E02 also differs from E03 in projection bottleneck and parameterization. We cannot attribute all observed differences solely to token semantics without further controls.

## 16. Second hypothesis: orthogonal tokenization axes

This is distinct from making multiple tokens per spatial patch and is worth preserving even if E03 fails.

Given feature tensor $F\in\mathbb{R}^{H\times W\times C}$, conventional spatial tokenization reshapes it to

$$T_{spatial}\in\mathbb{R}^{(HW)\times C},$$

while feature-axis tokenization reshapes it to

$$T_{feature}\in\mathbb{R}^{C\times(HW)}.$$

```text
                     Feature tensor H x W x C
                                |
               +----------------+----------------+
               |                                 |
        Slice spatial axis                 Slice feature axis
               |                                 |
      Each token describes                Each token describes
      multiple features at                spatial distribution
      one spatial location                of one feature
               |                                 |
               +----------------+----------------+
                                |
                        Shared attention
```

For each filter $k$, construct a global token

$$u_k=E_{global}(\operatorname{vec}(F_k))+K_k+P_{global}.$$

The projection may operate on a downsampled spatial grid to constrain dimensionality. Do not use only global average pooling if the hypothesis depends on retaining spatial distribution.

Appending nine global response tokens to 64 RGB tokens plus CLS gives $N=74$, only $74^2/65^2\approx1.30$ times baseline attention pairs. In contrast, nine local filter tokens per RGB patch give $N=641$.

Potential E14 variants:

- Flattened global feature maps.
- Spatially pooled grids per feature.
- Several coarse regions per feature (mixed granularity).
- Global RGB summary tokens as a matched-length control.
- Random global feature maps as a meaningful-filter control.

The potential benefit is allowing localized spatial content to attend directly to global feature distributions. The cost is a possible loss of fine-grained spatial information in the global projection, and resolution-specific projection parameters unless adaptive pooling or a resolution-independent encoder is used.

XCiT offers related channel-axis attention, but this proposal combines different token semantics in one sequence. Novelty is unestablished.

## 17. Further speculative direction: kernels as entities

The earlier conversation also raised the possibility of making kernel identities or actual coefficient arrays directly attendable. This is not the same as embedding a response map.

A possible future formulation would encode a kernel $W_k$ as a token $q_k=E_W(W_k)$ and pair it with response tokens carrying the same identity. If all kernels are fixed, these tokens are image-independent and may amount to learned constants; compare with ordinary type embeddings. A more meaningful extension could involve variable or dynamically selected kernels. No concrete experiment has been specified for this direction yet.

## 18. Project naming and publication posture

- SHITViT: Speculative Heterogeneous Input Tokenization for Vision Transformers.
- HETViT: Heterogeneous Evidence Tokenization for Vision Transformers, should respectable nomenclature become necessary.
- SHITViT: A Negative Result, should it not.

The proposed architecture, experimental settings, and effect threshold are provisional. No training runs, implementation benchmarks, or exhaustive prior-art/name searches have been performed. The code snippets are implementation sketches, not a finished notebook. All illustrative plots and attention matrices are explicitly hypothetical. A negative result is a useful deliverable if the protocol is reproducible and the controls are sound.


The immediate goal is not to establish a new SOTA architecture. It is to cheaply determine whether there is enough signal in the hypothesis to justify a more serious investigation.

## 19. Claude's notes (added 2026-12-07)

These notes are additions by Claude (the coding agent), kept separate so the original proposal
above stays readable as written. Where they change the plan, the change is stated here, not
silently edited into earlier sections.

### 19.1 Prior art, checked 2026-12-07

| Work | What it does | Bearing on this study |
|---|---|---|
| [ChannelViT (Bao et al., ICLR 2024)](https://arxiv.org/abs/2309.16108) | One set of patch tokens per input channel, shared patch projection, learned channel embedding; hierarchical channel sampling during training | Closest precedent. E08 (individual kernel tokens with shared projection and identity embedding) is essentially ChannelViT applied to filter-response channels. Cite it, and use its design choices (shared projection, channel embedding) as the reference implementation for E08 |
| [SatMAE (Cong et al., NeurIPS 2022)](https://arxiv.org/abs/2207.08051) | Multispectral bands grouped into separate token sets with a group (spectral) encoding; reports grouping helps | E03's layout (grouped evidence tokens sharing spatial position, plus a group embedding) has a precedent, for physical bands rather than derived filter responses |
| [MultiMAE (Bachmann et al., ECCV 2022)](https://arxiv.org/abs/2204.01678) | RGB, depth and semantic maps as separate token sets with shared positions in one ViT | Same "heterogeneous token sets" pattern, for separately measured or predicted modalities, under masked pretraining |
| [DaViT (Ding et al., ECCV 2022)](https://arxiv.org/abs/2204.03645) | Alternates spatial-window attention with channel-group attention, where each channel token spans the whole image | Directly relevant to §16 and E14/E15, alongside XCiT |
| [Scaling the Scattering Transform (Oyallon et al., ICCV 2017)](https://arxiv.org/abs/1703.08961) | Fixed wavelet-scattering front end for CNNs; hybrids beat end-to-end networks in the small-sample regime (CIFAR-10 subsets, STL-10) | Supports H1/H3 for CNNs. The question here is whether the same prior helps a ViT, and whether it matters how the evidence is tokenized |

What remains open, as far as these searches found: fixed analytical filter responses of an RGB
image presented as their own token types to a from-scratch ViT, compared against the same
evidence fused per patch and against random filters. Phrase the contribution as "a controlled
test of addressability for derived evidence", not as a new tokenization idea. The searches were
not exhaustive. Repeat them before any write-up, especially for 2025-2026 small-data ViT work.

### 19.2 Protocol changes I recommend

1. **Measure noise before screening.** The go/no-go threshold is 2 points, but one-seed screening
   cannot resolve 2 points if seed-to-seed spread is around 1 point, which is plausible for small
   ViTs on CIFAR-100 subsets. Run E00 with 3 seeds at 10% and 100% data first, then read the
   screen against that spread.
2. **The low-data step budget is an open decision (revised after Stage 1a).** At 10% data
   (4,500 images), batch 128 and 30 epochs give about 1,050 steps. That undertrains: training
   loss is still falling and seed spread is larger. I first recommended matching the 100%-data
   step count (10,530 steps) as the primary protocol, but Stage 1a (§19.3) shows that this is
   about 300 passes over the subset, memorised by around step 2,000. The useful budget is
   somewhere in between, and stronger augmentation moves it. Proposed: choose the 10% budget
   from E00's validation curve (for example where it plateaus, about 2,000-3,000 steps under
   crop+flip) and fix it before screening the other variants. Keep reporting the fixed-epoch
   protocol as secondary.
3. **The augmentation recipe matters as much as the architecture.** ViTs trained from scratch on
   CIFAR depend heavily on strong augmentation and regularization (RandAugment, mixup/cutmix,
   stochastic depth). Under the weak recipe in §8 (crop and flip), filter tokens may "win" only by
   making up for missing regularization. Screen with the weak recipe for cost, but confirm the
   main contrasts (E00, E02, E03, E04) under one standard strong recipe as well.
4. **Normalize each response group.** Sobel, Gabor and Gaussian outputs differ in scale by large
   factors. Standardize per channel using statistics from the training split (§6 already allows
   this; make it required), or the group projections learn scale rather than content.
5. **Keep the whole pipeline on the GPU.** Colab VMs have 2 vCPUs. CIFAR-100 as uint8 is about
   150 MB, so hold the training split in GPU memory and do augmentation and filtering on the GPU.
   A CPU DataLoader would be the bottleneck and would make the timing comparisons meaningless.
6. **Precision.** A T4 has no fast BF16, so use FP16 with gradient scaling there, or use an L4.
   Record which one was used: §8's "BF16 where supported" makes runs differ by hardware otherwise.
7. **Measured cost (Stage 0b, 2026-12-07, T4 at 1.07 units/hour, FP16, batch 128, 300 steps
   at 100% data; `results/colab/2026-12-07-bench-t4-r2`).**

   | Variant | Tokens | Tokenizer params | Images/s | s per 100%-data epoch | Peak MB | 30-epoch run |
   |---|---:|---:|---:|---:|---:|---:|
   | E00 | 64 | 21.7k | 4,612 | 9.8 | 590 | ~5 min, ~0.09 units |
   | E02 | 64 | 49.3k | 4,436 | 10.1 | 590 | ~5 min, ~0.09 units |
   | E03 | 256 | 50.7k | 1,104 | 40.8 | 1,717 | ~20 min, ~0.36 units |
   | E04 | 256 | 50.7k | 1,018 | 44.2 | 1,717 | ~22 min, ~0.39 units |
   | E05 | 256 | 50.7k | 949 | 47.4 | 1,715 | ~24 min, ~0.42 units |
   | E08 | 640 | 26.9k | 321 | 140.1 | 3,965 | ~70 min, ~1.25 units |
   | E09 | 256 | 51.6k | 956 | 47.1 | 1,715 | ~24 min, ~0.42 units |

   The backbone is 2.689M parameters in every variant. Tokens of 256 cost about 4.2-4.9x the
   64-token baseline, matching the §7 estimate of 4.58x. A one-seed screen of E00, E02, E03,
   E04, E05 and E09 at 10% and 100% data with 10,530 steps each is about 3.3 hours and 3.6
   units on a T4. Five seeds of the same is about 18 units: affordable, so spend on seeds as
   item 1 above suggests. These are T4 numbers. An L4 may be cheaper per run; measure it before
   any large batch of runs. E00 reached 26.6% top-1 after 5 epochs (val), so the pipeline learns.
   Session overhead is about 1 minute plus ~30 s for the data, so batch runs into sessions.

8. **Type-embedding scale is a confound for shared projections (found in Stage 0a).** With a
   shared projection (E06, E08), a token's provenance comes only from its type embedding,
   initialised at std 0.02 against token norms of about 0.6. In an overfitting check, E08 reached
   loss ~1.15 after 100 steps where the same tokens with separate projections reached ~0.03. A
   slow E08 or E06 in screening may therefore reflect this initialisation rather than the
   value of the evidence. If they matter, add a variant with a larger type-embedding init (for
   example std 0.2) or a higher learning rate on the type embeddings, and report both.

### 19.3 Stage 1a result: E00 seed-to-seed spread (2026-12-07)

Three seeds of the E00 baseline on a T4 (FP16), seeds varying initialisation, batch order and
augmentation with the data split held fixed (split seed 0). These runs used **zero-padded**
crops; the reflect-padding decision (§19.7) supersedes them, and the Stage 1 screen's E00 rows
are the rerun. Final validation top-1 on the 5,000
held-out training images; `results/colab/2026-12-07-seedvar-t4`, 0.80 units.

| Data | Protocol | Steps | Mean top-1 | SD over seeds | Range |
|---|---|---:|---:|---:|---|
| 100% | 30 epochs | 10,530 | 53.68 | 0.14 | 53.52-53.80 |
| 10% | matched steps | 10,530 | 22.17 | 0.23 | 21.98-22.42 |
| 10% | 30 epochs | 1,050 | 19.19 | 0.72 | 18.44-19.88 |

What this means:

- **Seed noise looks well below the 2-point threshold** for the 100% and matched-step protocols
  (SD 0.1-0.2 points), but three seeds give only a loose SD estimate, the estimate covers E00
  only, and a difference between two models carries about 1.4x the per-model noise.
  Recommendation: screen with 3 seeds rather than 1 (about 11 units for the §14 screen on a T4).
  The fixed-epoch 10% protocol is noisier (SD 0.7) and undertrained (training loss still 2.8
  and falling at the end).
- **Under matched steps, 10% data turns into memorisation.** Training loss reaches its floor
  (about 0.78 with label smoothing 0.1) by about step 2,000. Validation accuracy plateaus near 21%
  from then on while validation loss drifts up, and calibration degrades (ECE about 0.18 against
  about 0.02 at 100%). So the low-data comparison with crop+flip only mostly measures how well
  an inductive bias resists memorising 4,500 images. That is close to what H1 asks, but it also
  makes §19.2.3 urgent: with stronger augmentation the baseline will be much stronger at 10%,
  and a filter-token advantage could shrink or vanish.
- **At 100%, a longer schedule would likely score higher.** The cosine schedule ends at zero
  learning rate and validation loss is flat at the end, so the run did finish its schedule. But
  accuracy was still rising before the schedule ran out (+1.3 points over the last third), so the
  100-epoch confirmation runs should give higher absolute numbers.
- Not yet measured: variance from the **data split** itself (which 4,500 images form the 10%
  subset). At 10% that may exceed seed noise; one extra split seed in Stage 2 would show it.
- The 5,000-image validation set has a binomial standard error of about 0.6-0.7 points per
  model. Different models scored on the same images are paired, so this matters less for
  differences, but it is another reason to keep the official test set for confirmation.

### 19.4 Zero-padded crops create artificial edges in the filter channels (decision needed)

`augment` pads with zeros (black) before cropping, as torchvision's RandomCrop does by default.
The filter bank sees the black border as a strong edge. Measured on 5,000 training images with
the standardisation fitted on unaugmented images, the fraction of responses beyond 6 SD:

| Kernel | Unaugmented | Zero-pad crop | Reflect-pad crop |
|---|---:|---:|---:|
| Sobel x | 5.9e-4 | 92.7e-4 | 5.8e-4 |
| Laplacian | 4.4e-4 | 70.2e-4 | 6.0e-4 |
| Gabor 0 | 17.6e-4 | 151.6e-4 | 19.3e-4 |
| Gabor 45 | 10.8e-4 | 9.8e-4 | 9.4e-4 |
| LoG | 1.0e-4 | 31.1e-4 | 1.2e-4 |

The artefact appears only during training, never at evaluation, and it hits the filter tokens
(E01-E04, E06-E08) much harder than RGB tokens. It is therefore a confound in exactly the
comparisons of interest. Reflect padding removes it completely. Switching every variant to reflect padding is the clean fix, but it
also changes E00's augmentation, so the Stage 1a E00 numbers above (zero padding) would need
rerunning (about 0.8 units). An alternative that keeps zero-pad semantics is to pad after
normalisation with each channel's mean (0 in standardised units), which makes the border
"missing" rather than "black". Recommendation: reflect padding for all variants, decided
before the screen.

### 19.5 Variant definitions as implemented

`shitvit/variants.py` resolves rows of §9 that were open to interpretation as follows. Check
these before they enter a screen:

- **E01**: filters only, fused per patch with no RGB (sequence length 64, like E00).
- **E06** (per §9): E03 without type embeddings, with separate per-group projections kept.
  **E06s**: shared, zero-padded projection and no type embeddings (the cleaner identity
  ablation suggested in §9). **E06t**: shared projection with type embeddings, the partner E06s
  needs for a clean pairwise contrast.
- **E07**: a trainable 9-kernel bank (7x7, initialised from the random control) feeding group
  tokens like E03, rather than a learned multi-layer convolutional stem.
- **E08**: per-kernel tokens with one shared projection, ChannelViT-style (see 19.2.8 for its
  slow start).

### 19.6 Revised execution order

- **Stage 0a (local CPU, this laptop):** `shitvit/` package with kernels, tokenizers (RGB, fused,
  heterogeneous, random-filter, extra-RGB), the backbone and the training loop; the §13 tests;
  overfit a small batch with every tokenizer. Local torch is 2.2.2 (the last x86-macOS build), so
  this is slow but costs nothing.
- **Stage 0b (Colab, short):** throughput and VRAM per variant on a T4 (and an L4 for
  comparison), a few hundred steps each, and E00 learning on a real subset. This produces the
  cost table that sizes Stage 1.
- **Stage 1:** E00 seed variance is done (§19.3). Before the screen, decide the crop padding
  (§19.4), the 10% step budget (§19.2.2) and whether to screen under a stronger augmentation
  recipe too (§19.2.3). Then screen E00, E02, E03, E04, E05 and E09 at 10% and 100% with 3 seeds.
- Stage 2 as in §14.

### 19.7 Decisions for Stage 1 (owner, 2026-12-07)

1. **Crop padding: reflect, for every variant** (`--pad-mode reflect`, the default from this
   commit on; `config.json` records it). The zero-padded Stage 1a numbers in §19.3 are kept as
   a record but superseded.
2. **10% data step budget: 2,500 steps** (about 71 passes over the 4,500 images), with a full
   warmup-plus-cosine schedule ending at step 2,500. Fixed from E00's Stage 1a curve only,
   before any other variant ran: on the 10,530-step schedule, E00's validation top-1 is flat at
   about 20-21.5% from step ~1,050 to ~4,900 and its validation loss is lowest around steps
   1,050-1,400, so any value from 2,000 to 3,000 is defensible and 2,500 is the middle of the
   range the owner suggested. The screen evaluates every 250 steps at 10% so the curves show
   whether 2,500 also suits the 256-token variants. The 100% protocol stays 30 epochs (10,530
   steps); the 10%/30-epoch protocol (1,050 steps) is kept as secondary.
3. **Stronger augmentation: yes, as a separate arm after the weak-recipe screen,** for the main
   contrasts (E00, E02, E03, E04). Before it runs: check that the recipe adds no artificial
   edges to the filter channels (any black-filling geometric op, random erasing or cutmix can;
   re-measure the §19.4 table under the recipe), and choose its own 10% step budget from an
   E00 pilot, since stronger augmentation moves the plateau later.

**The strong recipe as implemented** (`--aug strong --mixup 0.8 --drop-path 0.1`):
the weak recipe's reflect-padded crop and flip, then brightness, contrast and saturation jitter
(±40%) per image (`data.augment_strong`); mixup with Beta(0.8, 0.8) in the training loop;
stochastic depth 0.1. No black fill and no pasted rectangles (so no cutmix or random erasing).

A first version also did one bilinear affine resampling per image (zoom-in, rotation up to
±15°, shifts; reflection fill). Measured against unaugmented images, it shrank the standardised
SD of the high-frequency filter channels by 15-34% (Laplacian x0.66, Gabors x0.75) while RGB was
unchanged: a train/eval shift that hits filter tokens only, the same kind of confound as §19.4.
It is kept as `augment_strong(..., resample=True)` but not used. Per-channel SD relative to
unaugmented images (`scripts/archive/strong_sd_shift.py`):

| Recipe | RGB | Sobel | Laplacian | Gabor | Gaussian | LoG |
|---|---:|---:|---:|---:|---:|---:|
| Reflect crop + flip | 1.00 | 0.99 | 1.02 | 0.97-1.01 | 1.00 | 0.99 |
| With resampling (rejected) | 0.99-1.01 | 0.85 | 0.66 | 0.75-0.77 | 1.04 | 0.83 |
| Strong, as used | 1.02-1.05 | 0.97 | 1.04 | 0.97-1.00 | 1.05 | 0.98 |

Fraction of responses beyond 6 SD (`scripts/archive/edge_outliers.py`, 5,000 training images):

| Kernel | Unaugmented | Zero-pad crop | Reflect-pad crop | Strong, as used |
|---|---:|---:|---:|---:|
| Sobel x | 5.9e-4 | 93.4e-4 | 5.8e-4 | 10.6e-4 |
| Laplacian | 4.4e-4 | 72.0e-4 | 5.7e-4 | 13.6e-4 |
| Gabor 0 | 17.6e-4 | 154.2e-4 | 17.9e-4 | 21.0e-4 |
| Gabor 90 | 15.4e-4 | 164.7e-4 | 16.9e-4 | 19.6e-4 |
| LoG | 1.0e-4 | 32.1e-4 | 1.2e-4 | 3.0e-4 |

The strong recipe's tails are 1.2-3x heavier (contrast jitter up to x1.4 scales every edge,
and RGB gets the same jitter); no border artefact like zero padding's 10-16x. An E00 pilot
(`jobs/launch_strongpilot.py`) gives the curve for choosing the strong arm's 10% budget; that
choice is made with the owner. (A mechanical rule, "first step within 1 point of the pilot's
best", gives 1,500 rather than 2,500 on the weak-recipe curve, so the budget stays a judgment
made from the curve; `scripts/archive/pick_budget.py`.)

**The screen** (`jobs/launch_screen.py`): E00, E02, E03, E04, E05 and E09, seeds 0-2, one T4
session per seed, run one after another (Colab refused a second concurrent GPU session).
Each run also saves per-example validation predictions (`val_preds.npz`:
top-5 classes and top-1 confidence) for paired comparisons. Estimated cost from §19.2.7: about
2.3 hours and 2.5 units per seed, about 7.5 units in all.

### 19.8 Seed-0 screen (partial) and three added controls (2026-12-08)

Seed 0 only, so these are hints, not results. Validation top-1 at 10% data, 2,500 steps, reflect
padding (`results/colab/2026-12-07-screen-t4-s0`); E00's seed SD in Stage 1a was 0.2-0.7 points:

| Step | E00 | E02 fused | E03 separate | E04 random sep. | E05 extra RGB | E09 2x2 |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 20.4 | 24.4 | 25.0 | 24.7 | 20.5 | 19.5 |
| 1,500 | 21.0 | 24.8 | 23.8 | 24.4 | 21.5 | 19.5 |
| 2,500 | 22.2 | 24.7 | 23.6 | 23.9 | 21.5 | 19.8 |

At 100% data (30 epochs): E00 54.26, E02 54.78.

What seed 0 hints:
- Filter evidence helps at low data (+1.4 to +2.6 over E00), and the gain shrinks at 100%.
- More tokens without new evidence do not help (E05, E09 at or below E00), so the gain is not
  sequence length or extra projections.
- Separate tokens are not ahead of fused at the end (E03 1.1 below E02 at about 4x the cost).
  E03 peaks earlier (25.0 at step 1,000) and then declines, so the 256-token variants may
  overfit sooner; the 2,500-step budget, fixed from E00, may favour 64-token models. Read the
  three-seed curves, not just the final point, before concluding anything about H4.
- Analytical and random filters give about the same result (E03 vs E04, 0.3 points), so H3 is
  not supported so far: the benefit may come from any fixed 7x7 local features, or simply from
  the larger receptive field crossing patch borders.

Three cheap controls (64 tokens each), added to tell those explanations apart. Interpretation
written before they ran:

| ID | Configuration | If it matches E02 | If it matches E00 |
|---|---|---|---|
| E00o | RGB only, each token sees a 10x10 window (patch plus 3 pixels each side, reflect at the border), stride 4 | The gain is receptive field, not filter evidence | Filter responses add something beyond seeing more pixels |
| E02r | E02 with E04's frozen random bank | Any fixed local features help: H3 fails for fused tokens too | Analytical filters matter when fused |
| E02t | E02 with a trainable bank (initialised from the random bank) | A learned conv stem does as well (the §9 E07 comparator) | Fixed filters help; learning them at 10% data does not |

Jobs: `jobs/launch_screen_s0rest.py` finishes seed 0 (its first session was lost when this Mac
slept: Colab reclaims a session roughly 35-40 minutes after its client stops polling).
`jobs/launch_controls.py` runs the three controls for seeds 0-2 under all three protocols (~1.2 h,
~1.3 units).

Held until three seeds are in: E06/E06s/E06t, E08 and the H7 attention mask, which only dissect
an E03-over-E02 advantage that seed 0 does not show. The screen keeps no model weights, so H2/H8
(corruption) cannot be read from it; they need the Stage 2 runs (or a run that saves weights).

### 19.9 Stage 1 screen and controls: three seeds (2026-12-08)

Weak recipe (reflect-padded crop + flip), T4, FP16, seeds 0-2, final validation top-1 (5,000
held-out training images). Paired differences in points, same seed = same split, initialisation,
batch order and augmentation (`python scripts/paired.py results/colab --aug weak`). Result sets:
`results/colab/2026-12-07-screen-t4-s{0,1,2}`, `2026-12-08-screen-t4-s0rest`, `2026-12-08-controls-t4`.

| Variant | 10%, 2,500 steps (primary) | 10%, 30 epochs (1,050 steps) | 100%, 30 epochs |
|---|---:|---:|---:|
| E00 baseline | 22.31 ± 0.48 | 20.69 ± 0.48 | 53.87 ± 0.90 |
| E02 fused filters | 24.90 ± 0.16 | 23.37 ± 0.47 | 55.00 ± 0.40 |
| E03 separate filter tokens | 23.93 ± 0.35 | 24.07 ± 0.13 | 52.10 ± 1.06 |
| E04 separate random filters | 23.86 ± 0.30 | 23.21 ± 0.52 | 52.43 ± 0.96 |
| E05 extra RGB token sets | 20.65 ± 1.10 | 19.34 ± 0.19 | 49.37 ± 0.67 |
| E09 2x2 patches | 20.11 ± 0.41 | 19.18 ± 0.12 | 51.41 ± 1.12 |
| E00o overlapping RGB windows | 21.81 ± 1.17 | 21.67 ± 0.87 | 49.95 ± 0.53 |
| E02r fused random filters | 24.14 ± 0.69 | 24.06 ± 0.25 | 54.01 ± 0.66 |
| E02t fused trainable filters | 22.53 ± 0.54 | 20.81 ± 0.72 | 52.81 ± 0.40 |

(mean ± SD over 3 seeds.) Key paired differences, primary protocol (10%, 2,500 steps):

| Contrast | Mean | Per seed |
|---|---:|---|
| E02 - E00 | +2.59 | +2.58 +2.06 +3.14 |
| E03 - E02 | -0.97 | -1.16 -0.62 -1.14 |
| E03 - E04 | +0.07 | |
| E02r - E02 | -0.76 | -1.04 -1.12 -0.12 |
| E02t - E00 | +0.22 | -0.12 -0.40 +1.18 |
| E00o - E00 | -0.50 | -0.82 -1.90 +1.22 |

At 100%: E02 - E00 +1.13 (all seeds positive); every other variant is at or below E00.
At 10% with 30 epochs: E03 - E02 is +0.70 (all three seeds positive); E03 - E00 +3.38.

**Reading, against §15 and the pre-registered table in §19.8:**

- **H1 (filters help at low data): supported for fused tokens.** E02 beats E00 by 2.6 points at
  10% (every seed), about the §15 threshold, and by 1.1 at 100%. The gain shrinks with data, as
  an inductive bias should.
- **H4 (separate tokens beat fused): not supported.** E03 is about 1 point behind E02 at the
  primary budget (every seed) and 2.9 behind at 100%, at about 4x the compute. Separate tokens
  are ahead only in the undertrained 1,050-step protocol (+0.7): they learn faster early and
  then fall behind, as the seed-0 curves suggested. §15's row applies: "feature augmentation
  helps; separate tokens have no demonstrated incremental advantage".
- **H3 (analytical beats random): weak.** Separate tokens: no difference (E03 vs E04).
  Fused: analytical ahead by 0.8 (10%) and 1.0 (100%), consistent in sign but small. Random fixed
  7x7 filters give about 70% of the fused gain at 10%.
- **Receptive field is not the explanation.** E00o (RGB tokens seeing the same 10x10 window)
  matches E00 at 10% and loses 3.9 points at 100%: seeing more pixels through a bigger linear
  projection does not reproduce the gain.
- **A trainable bank loses the gain** (E02t about equal to E00). Caveat: the response
  standardisation is fitted once at initialisation and goes stale as the kernels train, and
  the bank learns at the backbone's learning rate, so E02t is a weak test of "learned stem".
- **Token count hurts.** E05 and E09 are below E00 at every budget: more tokens without new
  evidence make a small ViT worse here.

**Strong-recipe pilot (E00, seed 0; `results/colab/2026-12-08-strongpilot-t4`):** at 10%
data, 10,530 steps, E00 reaches **31.86%** against 22.17% with the weak recipe on the same
schedule: +9.7 points from augmentation alone, about four times the filter gain. Training loss
stays near 2.5 (no memorisation) and validation accuracy climbs until about step 8,000-9,000.
At 100% data and 30 epochs it scores 49.28 against 53.87 (mixup and stochastic depth need a
longer schedule). The decisive next question is whether E02's 2.6-point gain survives under a
recipe that already supplies a large share of the missing inductive bias.

### 19.10 Strong-recipe arm (decided 2026-12-08, written before it ran)

The owner chose 10,530 steps at 10% data for the strong recipe (the 100%-data step count; the
strong recipe does not memorise the subset). E00, E02, E02r and E03, seeds 0-2; E00 seed 0 is
the pilot run (identical configuration). Job: `jobs/launch_strong.py`.

How the result will be read (paired differences, 10% data):

| Outcome | Reading |
|---|---|
| E02 - E00 stays near +2.6 | Filter evidence adds something augmentation does not: worth a Stage 2 confirmation (100 epochs, test set, corruptions) of E02 against E00 |
| E02 - E00 shrinks to under 1 point | The fused gain was mostly a substitute for augmentation; a negative result for H1 under a reasonable recipe |
| E03 - E02 turns positive | Separate tokens benefit from regularisation (they overfit sooner under the weak recipe); revisit H4 in Stage 2 with E04 and E06 |
| E02r - E02 grows | Analytical filters matter more once augmentation covers the generic prior (H3) |

### 19.11 Strong-recipe arm: three seeds (2026-12-08)

Strong recipe (§19.7), 10% data, 10,530 steps, T4, seeds 0-2; E00 seed 0 is the pilot run
(same configuration, and no change to `shitvit/` between its commit 33fe0a2 and the arm's
29c9f26, so it is properly paired). All 12 runs completed. `results/colab/2026-12-08-strong-t4`,
2.70 units (estimate was 1.9).

| Variant | Mean top-1 ± SD | vs E00 (per seed) |
|---|---:|---|
| E00 baseline | 31.57 ± 0.35 | |
| E02 fused filters | 32.81 ± 0.56 | +1.24 (+0.76 +0.70 +2.26) |
| E02r fused random filters | 32.43 ± 0.45 | +0.85 (+0.06 +0.92 +1.58) |
| E03 separate filter tokens | 32.19 ± 0.63 | +0.62 (+1.00 -0.06 +0.92) |

E03 - E02 is -0.62 (+0.24 -0.76 -1.34); E02r - E02 is -0.39 (-0.70 +0.22 -0.68).
Averaging the last five evaluations instead of the final point changes none of these by more
than 0.1. Per example, E02 is right where E00 is wrong on 434/431/482 images and the reverse on
396/396/369 (net +38, +35, +113 of 5,000). Mean validation curves:

| Step | 1,000 | 2,500 | 5,000 | 7,500 | 9,000 | 10,530 |
|---|---:|---:|---:|---:|---:|---:|
| E00 | 17.5 | 26.7 | 29.2 | 30.9 | 31.4 | 31.6 |
| E02 | 20.2 | 28.3 | 30.5 | 32.3 | 32.5 | 32.8 |
| E02r | 20.2 | 27.6 | 29.6 | 31.6 | 32.4 | 32.4 |
| E03 | 20.2 | 29.0 | 30.8 | 31.9 | 32.0 | 32.2 |

(`scripts/archive/strong_arm_check.py`.)

**Reading, against the table in §19.10.** The result falls between its first two rows, and
below §15's 2-point threshold:

- **The fused gain survives but is about halved: +1.24, every seed positive.** The gap is
  steady at +1.1 to +1.6 from step 2,500 to the end, so it is not a final-point fluke. But the
  mean leans on seed 2 (+2.26); the other two seeds give about +0.7, and three seeds cannot
  tell 0.7 from 2.
- **Separate tokens still do not beat fused** (E03 - E02 -0.62, mixed signs). E03 again leads
  early (steps 2,500-5,000) and falls behind, the same shape as under the weak recipe, so
  regularisation did not rescue H4. The "E03 - E02 turns positive" row does not apply.
- **Random filters still give about 70% of the gain** (0.85 of 1.24); E02r - E02 did not grow.
  The H3 row does not apply.
- Caveat: the weak and strong arms differ in step budget (2,500 against 10,530) as well as
  recipe, so "augmentation halves the gain" is not a clean contrast. The supported statement is
  that under the strong recipe at its own budget the fused gain is about 1.2 points.

**Next (decided before running): three more seeds of E00 and E02 only** (seeds 3-5, same
configuration, `jobs/launch_strong_more.py`, about 0.8 units), saving final weights
(`--save-weights`, new; training unchanged) so a corruption check (H2) can reuse them.
Decision rule on the six-seed paired mean of E02 - E00:

| Six-seed result | Reading |
|---|---|
| Mean at least 1.5 and at least 5 of 6 seeds positive | A real gain of roughly threshold size under strong augmentation: worth a Stage 2 confirmation of E02 against E00 |
| Otherwise | H1 closes as "about 1 point under a reasonable recipe, below threshold"; separate tokens (H4) are not supported under either recipe. Remaining question: robustness (H2), from the saved weights |

### 19.12 Six seeds of E00 and E02 under the strong recipe (2026-12-08)

Seeds 3-5 added (`results/colab/2026-12-08-strong-more-t4`, 0.91 units; final weights saved as
`model.pt` per run, kept locally, not in git).

| | Six seeds |
|---|---|
| E00 | 31.64 ± 0.32 |
| E02 | 33.11 ± 0.52 |
| E02 - E00 per seed | +0.76 +0.70 +2.26 +1.58 +1.34 +2.20 |
| E02 - E00 mean | **+1.47** (SD 0.68, standard error 0.28) |

**Against the rule in §19.11** (mean at least 1.5 and at least 5 of 6 positive): 6 of 6 seeds are
positive, but the mean is 1.47, so **the rule is not met**, by 0.03. Read as written: H1 closes
below threshold under the strong recipe. Stated plainly, the evidence is that fused filter
evidence gives a real gain (every seed, about 5 standard errors from zero) of roughly 1.5 points
at 10% data under strong augmentation, against 2.6 under the weak recipe, and short of §15's
2-point bar. Whether a reliable 1.5 points justifies a Stage 2 confirmation anyway is the
owner's call, not a rule outcome.

### 19.13 Corruption robustness check, H2/H8 (owner approved 2026-12-08; written before it ran)

The owner decided not to run Stage 2 for E02 against E00 (a confirmed ~1.5 points would mostly
re-validate Early Convolutions, 2021) and to run the robustness check instead. Models: the six
saved strong-recipe runs (E00 and E02, seeds 3-5, 10% data; §19.12). Data: the official clean test
set and all 19 CIFAR-100-C corruptions at severities 1-5 (Zenodo record 3555552, md5-checked).
CIFAR-100-C is built from the test images. Using it here is acceptable under §14 because
nothing is tuned on it: the models, the comparison and the reading below are fixed beforehand.
`shitvit/corrupt.py` (checks that each reloaded model reproduces its recorded validation top-1),
`jobs/launch_corrupt.py`.

Measure: paired per-seed differences E02 - E00 in clean test top-1 and in mean corruption top-1
over the 15 standard corruptions (all severities). The question is whether E02's advantage
grows under corruption beyond its clean advantage:

| Result (3 seeds) | Reading |
|---|---|
| Corruption gain exceeds clean gain by at least 1 point, all seeds the same sign | H2 supported: fixed filter evidence adds robustness, not just clean accuracy. Worth a follow-up (more seeds, E03 and E02r for the "separate" and "analytical" questions) |
| Within 1 point of the clean gain | No robustness beyond the clean gain: H2 not supported for fused filters |
| Corruption gain below clean gain by at least 1 point | Filter evidence makes the model more fragile under corruption |

H8 (descriptive, not a decision): the per-corruption profile of E02 - E00, grouped as noise
(gaussian, shot, impulse), blur (defocus, glass, motion, zoom), weather (snow, frost, fog),
digital (brightness, contrast, elastic, pixelate, JPEG). Expectation stated beforehand:
derivative and Gabor filters amplify high-frequency noise, so E02 may lose ground on noise;
standardised edge responses may help on contrast and fog.

### 19.14 Corruption robustness: result (2026-12-08)

`results/colab/2026-12-08-corrupt-t4`, 0.44 units. Every reloaded model reproduced its recorded
validation top-1 (to within 0.0002), and the clean test labels are in the same order as
CIFAR-100-C's. E02 - E00, paired over seeds 3-5 (`scripts/archive/corrupt_profile.py`):

| | E00 | E02 - E00 (per seed) |
|---|---:|---|
| Clean test top-1 | 31.9 | **+1.30** (+1.57 +1.26 +1.06) |
| Mean over 15 standard corruptions | 26.1 | **-1.48** (-1.67 -1.36 -1.40) |
| Mean over the 4 extra corruptions | | -1.13 |

**Against §19.13: the third row.** The corruption gain is 2.8 points below the clean gain, on
every seed. Fixed filter evidence makes the fused model *more* fragile under corruption: H2 is
not supported; the effect is the opposite.

Severity makes it worse steadily: -0.2, -1.1, -1.6, -2.1, -2.4 points at severities 1-5.

**H8, per-corruption profile** (mean over severities; every per-seed sign agrees):

| Group | Corruption: E02 - E00 |
|---|---|
| Noise | Gaussian -5.5, shot -4.5, speckle -4.5, impulse -2.4 |
| Blur | glass -7.3, zoom -2.3, Gaussian -2.1, motion -1.7, defocus -1.6 |
| Weather | snow -1.7, frost -1.3, spatter -0.2, fog **+1.2** |
| Digital | elastic -0.9, pixelate **+1.2**, brightness **+1.3**, JPEG **+1.6**, contrast **+1.8**, saturate **+2.2** |

**Measured against the clean gain** (corruption difference minus clean difference, per seed;
the measure §19.13 defined; added after review the same day, the first draft of this section
compared raw differences only and overstated the photometric gains):

| Corruption | Beyond clean gain (per seed) |
|---|---|
| saturate | +0.87 (+0.83 +0.86 +0.93) |
| contrast | +0.51 (+0.23 +0.43 +0.86) |
| JPEG | +0.31 (+0.09 +0.46 +0.40) |
| brightness, fog, pixelate | +0.03, -0.10, -0.15 (mixed signs) |
| elastic, spatter, frost, snow | -2.2, -1.5, -2.6, -3.0 |
| blur (defocus, motion, Gaussian, zoom) | -2.9, -3.0, -3.4, -3.6 |
| glass blur | -8.6 |
| noise (impulse, speckle, shot, Gaussian) | -3.7, -5.8, -5.8, -6.8 |

What the profile shows:

- **On photometric corruptions E02 keeps its clean advantage, and little more.** Only saturation
  and contrast add to it (+0.9 and +0.5, every seed positive); brightness, fog and pixelation do
  not. The expectation written in §19.13 was half right: contrast yes, though small; fog no.
- **On anything that changes fine spatial structure E02 loses its advantage and more:** noise
  (-3.7 to -6.8 beyond clean), blur (-2.9 to -3.6), weather with texture (snow, frost) and glass
  blur (-8.6, the worst; it shuffles neighbouring pixels).
- **A likely explanation, not tested here:** derivative, Laplacian and Gabor kernels amplify high
  frequencies, and the response standardisation is fixed from clean training images, so noisy
  or blurred inputs move the filter channels outside what the model saw in training. Zero-DC
  kernels are insensitive to brightness and colour changes, which fits the photometric rows. This
  is the same kind of sensitivity as the zero-padding artefact in §19.4, by analogy only.
  Measuring the filter-channel shift on CIFAR-100-C directly (the §19.4 outlier and SD script,
  run on the corrupted images; about 0.3 units) would test it.

**Caveats.** Three seeds of one pair of models (fused, 10% data, strong recipe); E03 (separate
tokens) and E02r (random filters) were not evaluated, because their runs did not save weights.
The strong recipe had colour jitter but no noise or blur augmentation, which is exactly where
the filters fail; noise augmentation would likely shrink the gap, but would then test a
different model.

**Where the study stands.** H1: fused filter evidence gives about +1.5 points clean at 10% data
under strong augmentation, below threshold. H4: separate tokens never beat fused. H3: random
fixed filters give about 70% of the gain. H2: filters cost about 1.5 points mean corruption
accuracy, with a clear and explainable profile (H8). The study's go/no-go verdict is **no-go**
for heterogeneous filter tokens as proposed; the robustness profile is the most informative
by-product.

**Scope of the no-go.** It covers local analytical-filter tokens (fused per patch or separate
per group) on CIFAR-100 from scratch. Not tested: the identity and mask ablations (H5-H7, E06,
E08), the orthogonal feature-axis tokens of §16 (E14/E15), which §16 asks to keep even if E03
fails, learned or pretrained evidence (E10-E12), and different sensors or modalities.
(Update: §16's feature-axis tokens were then tested as E14; see §19.17.)

### 19.15 Does the filter-channel shift explain the robustness profile? (written before it ran)

Owner approved 2026-12-08. `scripts/filter_shift.py` fits the analytical bank's standardisation
on the 10% training subset, exactly as in training. On a fixed sample of 2,000 test images, the
same in every corruption and severity, it measures each channel's SD relative to the clean
images, and the fraction of responses beyond 6 SD. It does this for the 9 filter channels and
for the 3 standardised RGB channels.

Per corruption, define the **excess filter shift** as the mean |log SD ratio| over the filter
channels minus the same over the RGB channels, averaged over severities. Compare it, over all
19 corruptions, with E02's corruption gain beyond its clean gain (§19.14). Spearman rank
correlation ρ:

| Result | Reading |
|---|---|
| ρ ≤ -0.6 | Supported: E02 loses where the filter channels move further than RGB does |
| -0.6 < ρ ≤ -0.2 | Partly: the shift explains some of the profile, not all |
| ρ > -0.2 | Not supported: look for another explanation, for example changes in spatial structure that leave channel SDs alone |

SD ratios are a coarse measure. A corruption can rearrange responses without changing their
spread, and glass blur may be one, so the per-corruption rows are reported as well as ρ.

### 19.16 E14: feature-axis tokens (§16), screen (written before it ran)

Owner approved 2026-12-08 as the last new idea before wrapping up. §16's orthogonal
tokenization: E00's 64 RGB patch tokens, plus **one global token per filter map**.

**Implementation** (`GlobalFeatureTokenizer`):
- Each of the 9 standardised filter maps is pooled to an 8x8 grid with two values per cell, the
  mean and the mean |response|. A plain mean cancels signed edge and texture responses.
- Each pooled map goes through its own linear projection to D=192, then gets a shared learned
  global position embedding and its type embedding.
- Sequence length is 73, against 64 for E00, so compute is about the same as E00.
- Tokenizer parameters: E14 246.7k, against 49.3k for E02 and 21.7k for E00. The backbone is the
  same 2.689M in every variant.

**Controls.** E14r uses E04's frozen random bank. E14g has 9 global tokens, each its own
projection of the 8x8 mean-pooled RGB image: same token count, no filter evidence (357k
tokenizer parameters).

**Runs** (`jobs/launch_e14.py`, about 2 units):
- Weak recipe, seeds 0-2: 10% data at 2,500 steps, and 100% data at 30 epochs. These pair with
  the Stage 1 E00 and E02 runs.
- Strong recipe, seeds 3-5, 10% data at 10,530 steps, E14 and E14g only, with saved weights.
  These pair with E00 and E02 seeds 3-5.
- Corruption evaluation of E00, E02, E14 and E14g at seeds 3-5.
- CIFAR-100-C downloads in the background during training. It shares the VM's 2 CPUs, so this
  session's timing figures are not comparable with earlier sessions.

**Reading** (paired differences at 10% data, both recipes):

| Result | Reading |
|---|---|
| E14 - E00 ≥ +1 and E14 - E14g ≥ +1, under both recipes | Global filter-map tokens carry useful evidence. If E14 also ≥ E02, feature-axis tokens match fusion at the same sequence cost: worth a follow-up (E15, global plus local) |
| E14 within 1 point of E14g | Extra global tokens act the same with or without filter evidence: nothing filter-specific |
| E14 ≤ E00 | No value from feature-axis tokens in this form |
| E14's corruption gain beyond its clean gain is clearly better than E02's (by at least 1 point, all seeds) | Pooling over the whole map averages noise away: feature-axis evidence is more robust than per-patch filter evidence. Expected direction, stated beforehand |

### 19.17 Results: filter shift (§19.15) and E14 (§19.16), 2026-12-08

`results/colab/2026-12-08-e14-t4`, 2.81 units. All 27 steps exited 0 and all 24 training runs
completed. Every reloaded model reproduced its recorded validation top-1. CIFAR-100-C matched
Zenodo's md5. Analysis: `scripts/archive/e14_shift_analysis.py`, `scripts/paired.py`.

**§19.15, filter shift: "partly" by the rule as written, by 0.01 (ρ = -0.21).** (Corrected the
same day: the first draft and its commit message said "not supported", which the pre-registered
rule does not say.) With 19 corruptions a ρ of -0.21 cannot be told apart from zero. Spearman
correlation between excess filter SD shift and E02's corruption gain beyond clean is -0.21 over
19 corruptions; with the beyond-6-SD fraction instead, -0.37. Contrast is the clearest
counterexample. It moves the filter channels' spread far more than RGB's (|log SD ratio| 0.92
against 0.35, because standardised edge responses scale with contrast), yet E02 does *better*
there (+0.5 beyond clean). Noise moves channel spreads only modestly (excess 0.07-0.12) yet
costs E02 the most (-3.7 to -6.8). So E02's fragility is not about the scale of its filter
inputs. A better candidate, untested here (tested in §19.18-19.19): per-patch filter tokens carry fine spatial structure
that noise and blur destroy, and that the model came to rely on.

**§19.16, E14: the first row of the pre-registered table applies.** Paired differences at 10%
data, validation top-1:

| Recipe | E14 mean | E14 - E00 | E14 - E02 | E14 - E14g | E14 - E14r |
|---|---:|---|---|---|---|
| Weak, 2,500 steps (seeds 0-2) | 26.87 | **+4.57** (+4.64 +4.56 +4.50) | **+1.97** (+2.06 +2.50 +1.36) | +4.29 | +3.59 |
| Strong, 10,530 steps (seeds 3-5) | 34.36 | **+2.65** (+2.48 +2.74 +2.74) | **+0.95** (+0.90 +1.40 +0.54) | +3.37 | (not run) |
| Weak, 100% data, 30 epochs | 54.22 | +0.35 (-0.36 +0.06 +1.34) | -0.78 | +1.24 | +1.29 |

Clean official test set, strong recipe, seeds 3-5: E14 - E00 **+2.73** (+2.18 +2.66 +3.36).

**Corruption** (CIFAR-100-C, 15 standard corruptions, seeds 3-5, paired):

| | Clean gain vs E00 | Mean-corruption gain vs E00 | Beyond clean |
|---|---:|---:|---:|
| E02 | +1.30 | -1.48 | -2.77 |
| E14 | +2.73 | **+2.75** (+2.40 +2.78 +3.08) | **+0.02** |
| E14g | -0.97 | -0.43 | +0.53 |

E14 keeps its whole clean advantage under corruption. E02 loses all of it and more. On corrupted
images E14 beats E02 by 4.2 points (+4.06 +4.14 +4.48). By group, beyond clean, E14 against E02:
noise +0.75 vs -5.50, blur -0.45 vs -4.30, weather -0.52 vs -1.80, digital +0.41 vs -0.10. The
robustness row of §19.16 applies: E14's beyond-clean figure exceeds E02's by 2.2-3.5 on every
seed.

**What this says:**

- **This E14 design beats E02,** with about double E02's gain at 10% data under the weak recipe
  and above it under the strong recipe, at about E00's cost (73 tokens, against E03's 256). It is
  not a clean "same evidence, different token axis" contrast: E14 differs from E02 in four ways
  at once. It adds an energy statistic (mean |response|), which E02, a linear projection of
  linear filter responses, never had. It also pools, places the evidence in global tokens, and
  uses a separate projection per filter. The energy statistic is the strongest suspect, and
  E14g (linear RGB) does not control for it. Clean controls exist, because an 8x8 pool cell is
  exactly one 4x4 patch: **E02e**, fusing each patch's mean and mean |response| per filter into
  its token (the same evidence, fused), and **E14m**, E14 with the mean only.
- **The analytical filters matter here** (E14 - E14r +3.6), unlike fused tokens, where random
  filters gave about 70% of the gain. H3 holds for the feature-axis form.
- **It is not the extra tokens or parameters.** E14g has the same 9 global tokens with more
  tokenizer parameters (357k against 247k) and is at or below E00 everywhere.
- **The benefit is a low-data one.** At 100% data E14 is level with E00 and below E02.
- **Robustness:** E14 is as robust as E00 (its corruption gain equals its clean gain), and far
  more robust than E02. It is not more robust than the baseline. Pooling a filter map over 4x4
  cells averages out pixel noise, and the mean
  |response| statistic is a texture-energy summary that survives blur better than per-pixel
  responses. That is a reasonable explanation, not a tested one.
- Prior art to check before claiming anything: E14's global tokens are close to classic pooled
  filter-energy descriptors, for example GIST (Oliva and Torralba, 2001: Gabor energies pooled
  on a coarse grid), here fed to a ViT as tokens next to the patches. A cell's mean |Gabor
  response| is also essentially a first-order scattering coefficient (modulus of a wavelet
  response, then local averaging; Mallat, Bruna), so §19.1's scattering reference already covers
  the *feature*; what would be new is only the tokenization. Both references are from memory.
- **Pairing checked:** `train.py`, `data.py`, `model.py` and `kernels.py` differ between the
  Stage 1 screen commits (594b030, 33fe0a2) and this run's (d566a7b) only by the strong-recipe
  and weight-saving additions, so the weak-recipe E14 runs pair properly with Stage 1.

**Against §15's threshold:** E14 beats E00 by well over 2 points at 10% data under both recipes.
Against the strongest relevant control, E02, it is +1.97 (weak) and +0.95 (strong) on clean
accuracy, just under and well under the bar. Under corruption it is +4.2.

**Caveats:**
- One design of global token, chosen before running (8x8 pooling, mean and mean |response|,
  separate projections), with no tuning and no ablation of its parts.
- Three seeds per arm and one data split.
- The test-set and corruption figures come from three strong-recipe seeds only.
- E14r was not run under the strong recipe or through corruption.
- E14 has about 5x E02's tokenizer parameters; E14g rules out parameter count as the
  explanation only for the tokens-of-RGB version.
- **Next, if pursued** (done: see §19.19)**:** E02e and E14m first (about 1 unit), to find out whether the gain comes
  from the energy statistic or from the global, feature-axis token form.

### 19.18 E02e, E14m and the fine-detail test (owner approved 2026-12-09; written before it ran)

Two controls separate what E14 adds (§19.17), and a third test checks the untested explanation
for E02's fragility: per-patch filter tokens carry fine spatial structure that noise and blur
destroy and the model relied on.

**New variants** (64 and 73 tokens, about E00's cost):
- **E02e**: each patch token is one Linear(66, D) of the RGB patch (48 values) plus that patch's
  9 filter means and 9 mean |response|. These 18 values are exactly E14's 8x8 cell statistics
  (unit-tested), so E02e is E14's evidence fused per patch, with no per-pixel filter detail.
  Tokenizer 25.2k parameters.
- **E14m**: E14 with the mean only in each global token (no mean |response|). 136.1k parameters.

**Runs** (`jobs/launch_ctrl14.py`, one T4 session, about 1.7 units): weak recipe, seeds 0-2, 10%
data, 2,500 steps, E02e and E14m (pairs with Stage 1 and §19.17). Strong recipe, seeds 3-5, 10%
data, 10,530 steps, with saved weights: E02e, E14m, and E14r (E14r closes a §19.17 caveat).
Corruption evaluation of those nine models, paired with the existing E00, E02 and E14 results.
`train.py`, `data.py`, `model.py` and `kernels.py` are unchanged since d566a7b.

**Channel-swap test** (`shitvit/swap.py`, no training, saved E02 models seeds 3-5). A CIFAR-100-C
image is a corrupted copy of the same-index test image (checked at the pixel level before use),
so E02 can take RGB from one copy and filter responses from the other. The filter maps split
exactly into patch means m and within-patch detail d. Conditions: A (RGB and filters corrupted,
the ordinary case), B (RGB corrupted, filters clean), C (RGB clean, filters corrupted), Cm
(only m corrupted), Cd (only d corrupted), and on clean images "d0" (d set to zero). Mixed inputs
never occur in training, so this locates where damage enters; magnitudes are approximate.
Groups: noise (gaussian, shot, impulse, speckle), blur (defocus, glass, motion, zoom, gaussian).

**Readings, fixed now.** Three seeds resolved E14 - E02 at about 2 points under the weak recipe
but only about 1 under the strong one, so the **weak recipe is the primary accuracy contrast**;
strong-recipe accuracy differences under about 1 point may not resolve.

| Contrast (weak, 10%, paired) | Result | Reading |
|---|---|---|
| E02e vs E14 | within 1 point, both ≥ 1 above E02 | The gain is the per-patch filter statistics, not the global token form: a feature finding |
| | E14 ahead by ≥ 1, E02e ≤ E02 + 0.5 | The feature-axis token form matters: a tokenization finding |
| | anything else | In between; report as such |
| E14m vs E14 | within 1 point | The energy statistic is not needed |
| | E14m ≥ 1 below E14 | The energy statistic carries much of the gain |

| Robustness (strong, seeds 3-5; corruption gain beyond clean gain, vs E00) | Reading |
|---|---|
| E02e ≥ -1 (E14 was +0.0) | E02's fragility came from per-pixel filter detail, not from fusing filter evidence |
| E02e ≤ -2 (E02 was -2.8) | Fusing filter evidence into patch tokens is fragile even without per-pixel detail |
| between | Both contribute |

| Swap test (E02, noise and blur groups, mean over severities) | Reading |
|---|---|
| B's beyond-clean deficit (vs E00 on corrupted images, minus the clean gain) is at most 1 point, while A's is at least 2 | The damage enters through the filter path |
| C's drop from clean ≥ half of A's | Corrupting the filter path alone does most of the damage |
| Cd's drop ≥ 75% of C's | The within-patch detail carries the damage (the explanation holds, for where damage enters) |
| Cm's drop ≥ 75% of C's | Patch-level averages carry it instead |
| clean_d0 at least 3 points below clean | E02 relies on within-patch filter detail on clean images; under 1 point means it barely uses it, and corrupted detail acts as injected noise rather than lost evidence |

### 19.19 Results: E02e, E14m, E14r strong, and the swap test (2026-12-09)

`results/colab/2026-12-09-ctrl14-t4`, 2.10 units (estimate 1.7). All 18 steps exited 0. Every
reloaded model reproduced its recorded validation top-1. In the swap test, condition A and the
clean condition reproduced the earlier `corrupt.json` figures exactly. CIFAR-100-C images line up with
their clean originals: checked on brightness severity 1 only, mean per-image pixel correlation
0.999 against 0.04 for a shuffled pairing. Analysis: `scripts/archive/ctrl14_analysis.py`.

**Accuracy, 10% data, validation top-1, paired by seed:**

| | Weak (seeds 0-2) | Strong (seeds 3-5) |
|---|---|---|
| E00 / E02 / E14 | 22.31 / 24.90 / 26.87 | 31.71 / 33.41 / 34.36 |
| **E02e** | **28.01** | **36.12** |
| E14m | 22.59 | 31.73 |
| E14r | 23.28 | 31.21 |
| E02e - E00 | **+5.70** (+5.76 +5.48 +5.86) | **+4.41** (+5.30 +3.72 +4.22) |
| E02e - E02 | **+3.11** (+3.18 +3.42 +2.72) | **+2.71** (+3.72 +2.38 +2.02) |
| E14 - E02e | -1.13 (-1.12 -0.92 -1.36) | -1.76 (-2.82 -0.98 -1.48) |
| E14 - E14m | **+4.29** (+4.26 +4.60 +4.00) | **+2.63** (+2.80 +3.40 +1.68) |
| E14m - E00 | +0.28 | +0.03 |
| E14 - E14r | +3.59 | +3.15 |

**Test set and CIFAR-100-C (strong, seeds 3-5), against E00:**

| | Clean test | Mean corruption top-1 | Clean gain | Corruption gain | Beyond clean (per seed) |
|---|---:|---:|---:|---:|---|
| E00 | 31.91 | 26.11 | | | |
| E02 | 33.21 | 24.63 | +1.30 | -1.48 | -2.77 (-3.24 -2.62 -2.46) |
| **E02e** | **35.90** | 26.01 | **+3.98** | -0.10 | **-4.08** (-4.02 -4.05 -4.18) |
| E14 | 34.65 | **28.86** | +2.73 | +2.75 | +0.02 |
| E14m | 31.93 | 26.36 | +0.02 | +0.25 | +0.23 |
| E14r | 31.83 | 26.71 | -0.08 | +0.60 | +0.68 |

Beyond clean by group, E02e: noise -7.6, blur -6.4, weather -2.4, digital -0.5 (E02: -5.5, -4.3,
-1.8, -0.1; E14: +0.8, -0.5, -0.5, +0.4).

**Swap test, E02 seeds 3-5** (top-1 %, mean over severities; E02 clean 33.2):

| Group | A (both corrupted) | B (filters clean) | C (only filters corrupted) | Cm (only patch means) | Cd (only within-patch detail) | E00 corrupted |
|---|---:|---:|---:|---:|---:|---:|
| Noise | 18.5 | 32.0 | 19.2 | 33.2 | 19.3 | 22.7 |
| Blur | 23.5 | 32.8 | 23.7 | 32.8 | 22.9 | 26.5 |
| Weather | 26.8 | 28.8 | 25.2 | 29.7 | 27.0 | 27.3 |
| Digital | 27.9 | 29.2 | 28.2 | 30.6 | 28.5 | 26.7 |

On clean images with the within-patch detail removed (d0), E02 falls from 33.2 to 10.2.

**Against the §19.18 readings:**

- **E02e vs E14: "anything else" by the rule as written.** E02e is not within 1 point of E14; it
  is 1.1 (weak) and 1.8 (strong) points *ahead*, on every seed. That is past the "feature finding"
  row in its own direction: the per-patch statistics, fused into the patch tokens, do at least as
  well as the global token form. The global form is not what produces E14's clean gain.
- **E14m vs E14: the energy statistic carries the gain.** Without mean |response|, E14m equals
  E00 under both recipes. The mean of the filter responses adds nothing.
- **Robustness: E02e ≤ -2, so fusing filter evidence into patch tokens is fragile even without
  per-pixel detail.** E02e loses more of its gain than E02 does (-4.1 against -2.8 beyond clean, on
  every seed), but its clean gain is larger, so on corrupted images it ends level with E00 (26.0
  against 26.1) and above E02 (24.6). E14 (28.9) is the only variant that is better than E00 under
  corruption.
- **Swap test: every row that predicts the fine-detail explanation holds,** for noise and blur.
  With clean filters, E02 barely notices noisy or blurred RGB (B within about 1 point of clean, far
  above E00 on the corrupted images), so the damage enters through the filter path. Corrupting the
  filters alone does about all of A's damage (C/A 0.95-0.97). Within the filter path, the
  within-patch detail carries all of it (Cd/C 1.00-1.09) and the patch means none (Cm/C 0.00-0.05).
  On clean images E02 relies heavily on that detail: removing it costs 23 points. For weather and
  digital corruptions the split is mixed (Cm/C about 0.4-0.5).
- **The two fragility results fit together.** Mean |response| per patch is not the patch mean: it
  is a summary of the same within-patch detail. So the explanation holds for where the damage
  enters E02, but pooling that detail into an energy statistic (E02e) does not cure it.

**What this says:**

- **The useful evidence is local high-frequency energy,** fed in as a nonlinear statistic (mean
  |response| per patch). Linear filter responses (E02) give 39-45% of E02e's validation gain at 10%
  data (a third on the test set), and their mean alone (E14m) gives nothing.
- **E02e is the best clean-accuracy variant of the study** and the cheapest filter tokenizer
  (25.2k parameters, 64 tokens): +5.7 (weak) and +4.4 (strong) over E00, +4.0 on the official test
  set. It beats E02 by more than §15's 2 points under both recipes, but not the strongest earlier
  control, E14 (+1.1 and +1.8). It is not a novel architecture: a fixed convolution, an absolute
  value and a 4x4 average pool, concatenated into the patch embedding, which is a one-layer
  nonlinear convolutional stem close to first-order scattering coefficients. The study has no
  learned nonlinear stem baseline (E02t was a trainable *linear* bank), so part of the +5.7 may
  only say that E00 lacks a nonlinear stem; the Early Convolutions caveat (§19.13) applies even
  more strongly here. Discriminating controls, not run: a small trainable conv, nonlinearity and
  pool stem at 64 tokens, and E02e with the random bank.
- **The same numbers placed in 9 global tokens (E14) are robust; fused into every patch (E02e)
  they are fragile.** E14 gives up about 1.3 clean points for full robustness. Why identical
  evidence behaves so differently by location is not explained here. Candidates: (1) E14 relies on
  the energy less (smaller gain); (2) attention limits how far 9 shifted tokens can move the
  representation, while a shift in every patch token moves all of it; (3) a global token's
  projection sees a filter's whole 8x8 map, so it can encode each region's energy relative to the
  rest of the image, which a roughly uniform rise in energy (noise) leaves largely intact, while a
  patch token sees only its own absolute level. A swap test on the saved E14 weights (clean RGB
  with corrupted global tokens, and the reverse; no training, about 0.4 units with the download)
  would separate (1) from (2) and (3).
- **Noise and blur break filter evidence through high-frequency content,** both the per-pixel
  detail (E02) and the energy statistic (E02e). Neither model saw noise or blur in training, so
  noise and blur augmentation would likely shrink the fragility; that would be a different model.
- E14r under the strong recipe adds nothing over E00 (-0.5), so H3 holds for the feature-axis
  form under both recipes.

**Caveats:** three seeds per arm, one split, one fixed design of each variant. E02e and E14m
were not run at 100% data. The swap mixes
inputs never seen in training, so its magnitudes are approximate. Test-set and corruption figures
come from the strong-recipe seeds 3-5 only.

### 19.20 Why location decides robustness, and what E02e's gain is (written before it ran)

The owner approved (2026-12-09) the E14 swap test and the open questions of §19.19, and gave a
standing approval for further unagreed runs within 25 more units. One T4 session
(`jobs/launch_why.py`, about 4 units).

**New variants** (`shitvit/variants.py`; each 64 or 73 tokens):

| ID | What it is | Question |
|---|---|---|
| E02er | E02e with E04's frozen random bank | Does the energy of *any* fixed filters help, or of the analytical ones? |
| E02et | E02e with a trainable bank (initialised from the random bank), BatchNorm after it | Does learning the filters (with the same nonlinearity and pooling) do as well? |
| E07c | A learned 3-layer conv stem (3x3 convs, BatchNorm, ReLU; 3->48->96->192, strides 1, 2, 2; then 1x1), 64 tokens, about 245k parameters | The "Early Convolutions" comparator §19.19 said was missing |
| E02en | E02e with each patch's energy divided by the image's mean energy, per kernel | Candidate 3: is the damage the overall energy *level*? If so, relative energy should keep accuracy and be robust |
| E02e14 | E02e's patch tokens plus E14's 9 global tokens | Do the two placements combine (accuracy of E02e, robustness of E14)? |

Runs: each new variant under the weak recipe (seeds 0-2, 10%, 2,500 steps) and the strong
recipe (seeds 3-5, 10%, 10,530 steps, weights saved, then CIFAR-100-C). E02e at 100% data, weak
recipe, 30 epochs, seeds 0-2 (a §19.19 caveat).

**Evidence-swap test** (`shitvit/swap2.py`) on the saved E14 and E02e models (seeds 3-5), and on
E02en and E02e14 once trained. Conditions A (all corrupted), B (evidence clean), C (only evidence
corrupted), Crel (as C, with each kernel's energy rescaled per image to the clean image's mean
level), and on clean images X (evidence taken from another image). Groups: noise and blur as in
§19.18.

**Readings, fixed now** (weak recipe is primary for clean accuracy, as in §19.18; robustness is
"beyond clean" against E00 under the strong recipe):

| Test | Result | Reading |
|---|---|---|
| Reliance R = clean − X; damage D = clean − C (noise+blur) | E14's R less than half E02e's, D/R similar | Candidate 1: E14 is robust because it relies on the energy less |
| | E14's D/R less than half E02e's | Candidates 2 or 3: the same evidence does less damage per unit of reliance in global tokens |
| Crel vs C (E02e, noise+blur) | Crel recovers ≥ 75% of C's drop | The damage is the overall energy level (candidate 3) |
| | Crel recovers < 25% | The damage is in the pattern of energy, not its level |
| E02en (strong) | beyond clean ≥ -1 and clean gain within 1 point of E02e | Relative energy gives E02e's accuracy *and* robustness: the practical design |
| | beyond clean ≤ -2 | Removing the level shift does not cure fragility |
| E02e14 | clean within 0.5 of E02e and beyond clean ≥ -1 | The two placements combine |
| E02er vs E02e (weak) | within 1 point | Energy of any fixed filters helps; the analytical bank is not special |
| | ≥ 1 below | The analytical filters matter |
| E07c vs E02e (weak) | E07c ≥ E02e - 1 | E02e's gain is the generic "nonlinear stem" effect (Early Convolutions) |
| | E02e ≥ E07c + 1 | A fixed filter-energy stem beats a learned conv stem at 10% data (the scattering result, in a ViT) |
| E02et vs E02e | descriptive | Learned vs fixed filters, same nonlinearity |

### 19.21 Results of §19.20 (2026-12-09)

`results/colab/2026-12-09-why-t4`, 4.72 units (estimate 4). All 37 steps exited 0. Every reloaded
model reproduced its recorded validation top-1, and the swap test's clean condition reproduced
each model's clean test top-1 exactly. Analysis: `scripts/archive/why_analysis.py`.

**Validation top-1, 10% data** (mean of 3 seeds; paired differences per seed in the script output):

| | E00 | E02e | E02er | E02et | E02en | E02e14 | E07c | E14 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Weak (seeds 0-2) | 22.31 | 28.01 | 23.46 | 25.25 | 26.27 | 29.60 | 29.29 | 26.87 |
| Strong (seeds 3-5) | 31.71 | 36.12 | 31.74 | 34.69 | 37.03 | 37.11 | **39.73** | 34.36 |

At 100% data (weak, 30 epochs): E02e 56.80 against E00 53.87 (+2.93) and E02 55.00 (+1.80).
Unlike E14, E02e keeps a gain at full data.

**Official test set and CIFAR-100-C** (strong recipe, seeds 3-5):

| | Clean | Mean corruption | Clean gain vs E00 | Beyond clean (per seed) |
|---|---:|---:|---:|---|
| E00 | 31.91 | 26.11 | | |
| E02e | 35.90 | 26.01 | +3.98 | -4.08 |
| E02er | 32.43 | 27.04 | +0.52 | +0.41 |
| E02et | 35.28 | 25.80 | +3.37 | -3.68 |
| **E02en** | 36.94 | **31.04** | +5.02 | **-0.09** (-0.32 +0.23 -0.18) |
| E02e14 | 36.67 | 27.15 | +4.76 | -3.72 |
| **E07c** | **39.98** | 29.18 | **+8.06** | -5.00 (-4.85 -4.76 -5.38) |
| E14 | 34.65 | 28.86 | +2.73 | +0.02 |

**Evidence swap** (noise and blur groups, mean over severities; R = clean minus X, how much the
model relies on its evidence; drops are from clean):

| | R | Drop A | Drop B (evidence clean) | Drop C (only evidence corrupted) | Drop Crel | D/R = C/R | Crel recovers |
|---|---:|---:|---:|---:|---:|---:|---:|
| E14 | 24.1 | 7.0 | 1.4 | 5.0 | 1.5 | 0.21 | 70% |
| E02e | 28.3 | 14.1 | 1.4 | 14.6 | 3.6 | 0.51 | 75% |
| E02en | 27.2 | 7.3 | 2.4 | 4.9 | 4.9 | 0.18 | 0% (by construction) |
| E02e14 | 30.7 | 13.5 | 0.9 | 13.8 | 3.2 | 0.45 | 77% |

**Against the §19.20 readings:**

- **E07c vs E02e: E07c ≥ E02e - 1, so E02e's gain is the generic nonlinear-stem effect.** A learned
  3-layer conv stem beats E02e by 1.3 (weak) and 3.6 (strong), and E00 by 7.0 and 8.0 (+8.1 on the
  test set). This reproduces Early Convolutions (2021) at CIFAR scale; it is the best clean model
  of the study by a wide margin under the strong recipe (under the weak recipe it is level with
  E02e14). It is also the most fragile (-5.0 beyond clean, -10.6 on noise),
  though its large clean gain still leaves it above E00 under corruption (29.2).
- **E02er vs E02e: ≥ 1 below (-4.6 weak, -4.4 strong), so the analytical filters matter** for the
  energy form. Random-filter energy gives almost nothing, and is not fragile either.
- **E02et vs E02e** (descriptive): learning the filters with the same nonlinearity and pooling is
  worse than the fixed analytical bank (-2.8 weak, -1.4 strong), and as fragile.
- **Reliance and damage: the "D/R less than half" row applies.** E14 relies on its evidence nearly
  as much as E02e does (R 24 against 28, not less than half), so candidate 1 is out. The same
  corruption does far less damage per unit of reliance in E14 (D/R 0.21 against 0.51).
- **Crel vs C for E02e: recovers 75.2% (drop 14.56 -> 3.62; threshold 75%): the damage is mostly
  the overall energy level** (candidate 3), by a margin of 0.2 points. Rescaling the corrupted energy back to the clean image's level
  removes three quarters of the damage, for E02e, E02e14 and (70%) E14.
- **E02en: the first row applies. Relative energy gives E02e's accuracy and robustness together.**
  Beyond clean -0.09 (all seeds within 0.4 of zero), clean test +5.0 over E00 (1.04 above E02e:
  the row asked for "within 1 point"; its intent, no loss of accuracy, is met, its letter is not), and
  the **best mean corruption accuracy of any model, 31.0**: 4.9 above E00, 1.9 above E07c, and 2.2
  above E14. Its D/R (0.18) matches E14's. Caveat: under the weak recipe E02en is 1.7 below E02e on
  validation (strong: 0.9 above), so its clean advantage depends on the recipe.
- **E02e14: the placements do not combine.** Clean +4.8 (above E02e), but beyond clean -3.7: the
  fragile patch-level energy dominates, and the global tokens do not protect it.

**What this says:**

1. **For fused energy, the robustness puzzle is solved in the sense tested.** The energy
   statistic breaks under noise and blur mostly because the overall energy level moves. E02en removes the level explicitly, by dividing each patch's energy by the image's mean.
   This is **divisive normalisation**, a classic model of V1 gain control (Heeger, 1992;
   Carandini and Heeger, 2012, from memory: check before citing) and the local response
   normalisation of early CNNs. Here it buys full robustness for no clean cost under the strong
   recipe. This holds for the fused form. Why E14 tolerates the level shift better was not
   separated: the "D/R less than half" row reads "candidates 2 or 3", and E14's own Crel recovery
   (70%) shows the level shift damages it too, only less. That its global projection weighs
   regions against each other is a candidate, not a finding.
2. **Under the strong recipe, the best clean model is the plain learned conv stem (E07c),** which
   is fragile. Under the weak recipe, which §19.20 made primary for clean accuracy, E02e14 (29.60)
   and E07c (29.29) are level. The best
   model under corruption is E02en. The clear next question is whether the same divisive
   normalisation, applied to E07c's learned features, gives both.
3. The original hypothesis (heterogeneous tokens) stays a no-go. What survives is a different
   and more specific finding: fixed or learned nonlinear stems help small-data ViTs a lot. For
   the fixed energy stem, its corruption fragility comes mostly from shifts in overall feature
   level, which per-image divisive normalisation removes. Whether the same holds for a learned
   stem (E07c) is untested; §19.22 tests it.

### 19.22 Normalisation inside a learned conv stem (written before it ran)

Under the owner's standing approval (§19.20). E07c, the learned conv stem, is the best clean model
and the most fragile (§19.21). Two explanations: (a) its BatchNorm uses running statistics from
clean training images, a known source of corruption fragility; (b) corruption shifts the overall
level of its features, as for E02e, which divisive normalisation removed in E02en.

**Variants** (same 3-layer stem, 64 tokens):

| ID | Stem normalisation |
|---|---|
| E07c0 | none (conv with bias, ReLU) |
| E07ci | InstanceNorm with affine parameters in place of BatchNorm (the standard comparator) |
| E07cn | no BatchNorm; after every ReLU, each channel divided by its own per-image spatial mean (eps 1e-3). The division sits after each ReLU, not only at the end, because with normalisation layers in between a level shift is no longer a pure rescaling |

Runs: weak recipe seeds 0-2 and strong recipe seeds 3-5 (weights saved, CIFAR-100-C), as before.
No-training check (`shitvit/stemrel.py`) on the saved E07c models and the new E07c0 models:
rescale each channel of the last feature map (before the 1x1 conv) of a corrupted image to the
clean image's per-image mean ("Arel"), and report the share of the noise-and-blur drop recovered.
`jobs/launch_stemnorm.py`, about 2 units.

**Readings** (strong recipe, seeds 3-5, test set and CIFAR-100-C; "beyond clean" against E00):

| Result | Reading |
|---|---|
| E07c0 beyond clean at least 2 points better than E07c's -5.0 | BatchNorm's frozen statistics are a large part of E07c's fragility |
| E07cn beyond clean ≥ -1 and clean within 1.5 points of E07c | Divisive normalisation carries over to a learned stem: most of E07c's accuracy and E00-level robustness together |
| E07cn beyond clean ≤ -3 | It does not carry over |
| E07ci within 1 point of E07cn on both clean and beyond clean | The result is "use instance normalisation"; divisive normalisation adds nothing over it |
| stemrel: Arel recovers ≥ 75% of E07c's noise-and-blur drop | E07c's fragility is mostly a channel-level shift, as for E02e |
| stemrel: Arel recovers < 25% | E07c's fragility is not a level shift |

Weak-recipe accuracy is reported alongside, paired as usual.

### 19.23 The §19.22 session was lost; E07cn fixed and rerun (2026-12-13, written before the rerun)

The §19.22 session (`results/colab/2026-12-09-stemnorm-t4`, at most 1.13 units) ended when this
laptop crashed about 32 minutes in; Colab reclaimed the VM. Completed: the weak-recipe runs of
E07c0, E07ci and E07cn (seeds 0-2) and one strong E07cn run. E07ci seed 3 stopped at step 9,500;
nothing else ran, so none of §19.22's readings can be made from that session.

**E07cn never trained.** In all four of its runs the validation loss is identical to the last
digit at every evaluation and the training loss stays at chance (about 4.63), although each run
exited 0. The likely cause: under fp16 autocast, the backward of `x / (mean + 1e-3)` carries
`1 / (mean + 1e-3)^2`, up to 1e6 for a near-dead channel, which does not fit in fp16. Every
optimizer step was skipped by the gradient scaler. (Not reproduced directly: fp16 autocast
cannot be run on this laptop's CPU.) Those runs say nothing about divisive normalisation.

**Deviation from §19.22, stated before rerunning:** `DivNorm` now computes in float32 inside
the autocast region. The operation is unchanged, including eps 1e-3; only its numerical
precision differs. `train.py` now stops with exit code 3 if the gradient scaler's scale falls
below 2^-8, so a run whose steps are all skipped can no longer look complete. Neither change
affects E07c0 or E07ci, whose six weak-recipe runs from the lost session are kept and paired as
planned. Weak-recipe results so far (validation top-1, 10% data, descriptive only):

| | Mean | vs E07c (per seed) | vs E00 |
|---|---:|---|---:|
| E07c0 | 25.27 | -4.0 (-2.8 -4.1 -5.1) | +3.0 |
| E07ci | 26.44 | -2.9 (-1.7 -3.5 -3.3) | +4.1 |

Rerun (`jobs/launch_stemnorm2.py`, about 2.5 units): a 200-step fp16 E07cn smoke check that
aborts the job unless it learns; E07cn weak seeds 0-2; all strong runs (E07cn, E07ci, E07c0,
seeds 3-5); CIFAR-100-C; stemrel. The §19.22 readings apply unchanged.

### 19.24 Results of §19.22: normalisation inside the learned conv stem (2026-12-13)

`results/colab/2026-12-13-stemnorm2-t4`, 2.24 units, plus the E07c0 and E07ci weak runs from
`2026-12-09-stemnorm-t4` (§19.23). All steps exited 0. The E07cn smoke check learned (validation
top-1 4.9% after 200 steps, against chance in the lost session). Every reloaded model reproduced
its recorded validation top-1, and stemrel's clean figure matched `corrupt.json` exactly.
Analysis: `scripts/archive/stemnorm_analysis.py`.

**Validation top-1, 10% data** (mean of 3 seeds; paired differences against E07c, per seed):

| | Weak (seeds 0-2) | vs E07c | Strong (seeds 3-5) | vs E07c |
|---|---:|---|---:|---|
| E00 | 22.31 | | 31.71 | |
| E07c (BatchNorm) | 29.29 | | 39.73 | |
| E07c0 (none) | 25.27 | -4.02 (-2.80 -4.12 -5.14) | 35.66 | -4.07 (-3.86 -4.38 -3.98) |
| E07ci (InstanceNorm) | 26.44 | -2.85 (-1.68 -3.54 -3.34) | 36.69 | -3.05 (-2.58 -3.00 -3.56) |
| E07cn (divisive) | 24.21 | -5.08 (-5.16 -4.48 -5.60) | 35.64 | -4.09 (-4.60 -4.44 -3.24) |
| E02en (for reference) | 26.27 | | 37.03 | |

**Official test set and CIFAR-100-C** (strong, seeds 3-5, against E00):

| | Clean | Mean corruption | Clean gain | Beyond clean (per seed) | Noise / blur beyond clean |
|---|---:|---:|---:|---|---|
| E00 | 31.91 | 26.11 | | | |
| E07c | **39.98** | 29.18 | +8.06 | -5.00 (-4.85 -4.76 -5.38) | -10.6 / -5.9 |
| E07c0 | 35.98 | 28.87 | +4.07 | -1.31 (-1.52 -0.65 -1.77) | -2.6 / -2.1 |
| E07ci | 36.97 | 30.64 | +5.05 | -0.53 (-0.69 -0.35 -0.54) | -3.1 / -1.1 |
| E07cn | 35.60 | 29.55 | +3.68 | -0.25 (-0.10 +0.34 -0.98) | -1.7 / -0.5 |
| E02en | 36.94 | **31.04** | +5.02 | -0.09 (-0.32 +0.23 -0.18) | -1.3 / +0.8 |

**Stemrel** (noise and blur, mean over severities): rescaling each channel of the last stem
feature map to the clean image's per-image mean recovers **60.8%** of E07c's drop (15.1 -> 5.9
points; per seed 61%, 62%, 59%), and 61.3% of E07c0's (9.4 -> 3.7).

**Against the §19.22 readings:**

- **E07c0: the BatchNorm row applies.** Beyond clean -1.3 against E07c's -5.0, 3.7 points better
  on every seed. Caveat: E07c0 also has half E07c's clean gain (+4.1 against +8.1), so it has less
  to lose; without BatchNorm the stem both learns less and breaks less.
- **E07cn: neither the "carries over" nor the "does not carry over" row.** Its robustness meets
  the first row (beyond clean -0.25, at least -1), but its clean accuracy does not: 4.4 points
  below E07c on the test set, against a bar of 1.5. Divisive normalisation makes the learned stem
  robust, at the cost of most of what made it accurate.
- **E07ci vs E07cn: the row is not met by its letter.** Beyond clean is within 1 point (-0.53 against
  -0.25), but clean is not: E07ci is 1.4 points *ahead* on the test set (1.05 on strong
  validation, 2.2 on weak). Past the row in its own direction: divisive normalisation adds
  nothing over instance normalisation, which is at least as good.
- **Stemrel: between the rows (61%, not ≥ 75% or < 25%).** A channel-level shift accounts for
  most of E07c's noise-and-blur damage but not all of it; E07c0, without BatchNorm, shows the same
  share.

**What this says:**

1. **Every way of taking BatchNorm out of the stem removes most of its corruption fragility and
   about half of its clean gain.** No variant keeps both. E07c's extra clean accuracy and its
   fragility appear together, and here they could not be separated.
2. **The learned stem with instance norm (E07ci) and the fixed energy stem with divisive
   normalisation (E02en) end up in the same place:** clean test 36.97 against 36.94, mean
   corruption 30.64 against 31.04, both at about E00-level robustness. A learned stem matches the
   fixed analytical one once both normalise per image, but does not beat it.
3. **Under corruption the best model of the study is still E02en (31.0),** with E07ci close behind
   (30.6). Under clean conditions it is still E07c.
4. Not tested: the reason for E07c's fragility beyond the 61% level shift, and whether a stem that
   uses BatchNorm during training but per-image statistics at evaluation keeps both properties.
   Caveats as before: three seeds per arm, one split, 10% data only.

### 19.25 BatchNorm in training, per-image statistics at evaluation (written before it ran)

Owner approved 2026-12-19, as a cheap follow-up to §19.24 before plotting. §19.24 found that
taking BatchNorm out of the conv stem removes most of E07c's fragility and about half its clean
gain. Open question: is the fragility BatchNorm's *frozen running statistics* at evaluation,
rather than BatchNorm in training? If so, a stem trained with BatchNorm but evaluated with
per-image statistics could keep both.

**No training.** The saved E07c models (strong recipe, seeds 3-5) are evaluated on the official
test set and CIFAR-100-C with each BatchNorm layer's running statistics replaced by
(`shitvit/corrupt.py --bn-eval`):
- **image**: each image's own per-channel mean and variance; learned scale and shift kept. Each
  image's prediction is independent of the others: a usable model.
- **batch**: the statistics of the evaluation batch: 2,000 images, all of one corruption at one
  severity. This is test-time BatchNorm adaptation (Schneider et al., 2020, from memory: check
  before citing). It needs a batch of images that share a shift, so it is descriptive only.

The same is done for E02et (trainable filter bank plus BatchNorm, beyond clean -3.7; §19.21),
descriptively. Each model's weights are first checked against its recorded validation top-1
with running statistics. `jobs/launch_bnstat.py`, about 0.6 units.

**Readings** (E07c with "image" statistics, strong recipe, seeds 3-5; "beyond clean" against E00,
as before; E07c with running statistics: clean 39.98, beyond clean -5.0):

| Result | Reading |
|---|---|
| Clean within 1.5 points of 39.98 and beyond clean ≥ -1 | BatchNorm's frozen statistics are the fragility; per-image statistics at evaluation keep both accuracy and robustness |
| Beyond clean ≥ -1, clean more than 1.5 points lower | Per-image statistics cure the fragility but the train/evaluation mismatch costs clean accuracy |
| Beyond clean between -1 and -3 | The frozen statistics are part of the fragility |
| Beyond clean ≤ -3 | The frozen statistics are not the main source of E07c's fragility |

### 19.26 Results of §19.25: BatchNorm statistics at evaluation (2026-12-19)

`results/colab/2026-12-19-bnstat-t4`, 0.85 units. A first attempt
(`2026-12-19-bnstat-t4-fail1`, 0.34 units) evaluated nothing: its silent dataset download was
killed by the job's 15-minute stall watchdog. Every model reproduced its recorded validation top-1
with running statistics before the switch. Analysis: `scripts/archive/bnstat_analysis.py`.

Strong recipe, 10% data, seeds 3-5; gains and "beyond clean" against E00 (clean 31.91, mean
corruption 26.11):

| Model, BatchNorm statistics at evaluation | Clean test | Mean corruption | Clean gain | Beyond clean (per seed) |
|---|---:|---:|---:|---|
| E07c, running (as trained) | 39.98 | 29.18 | +8.06 | -5.00 (-4.85 -4.76 -5.38) |
| E07c, per image | 22.16 | 18.95 | -9.75 | +2.59 (+2.55 +2.72 +2.51) |
| E07c, per test batch* | **40.50** | **34.89** | +8.59 | +0.19 (+0.40 +0.18 -0.01) |
| E02et, running | 35.28 | 25.80 | +3.37 | -3.68 |
| E02et, per image | 28.22 | 24.33 | -3.69 | +1.91 |
| E02et, per test batch* | 35.21 | 29.92 | +3.29 | +0.51 |

\* Each batch is 2,000 test images of one corruption at one severity. This assumes the shift is
shared across a batch: a test-time adaptation setting, not a model scoring one image at a time.

**Against the §19.25 readings: the second row by its letter** ("beyond clean ≥ -1, clean more than
1.5 points lower"). But the cost is far beyond what that row had in mind: per-image statistics drop
E07c from 40.0 to 22.2 clean, 9.8 points *below* E00. Its positive beyond-clean figure only means
it has no gain left to lose. Per-image statistics at evaluation break the trained model; they do
not cure it. Two likely reasons, not tested: a single 32x32 image has very different channel
statistics from a batch of 128, and per-image normalisation removes contrast and brightness
information the model learned to use.

**The batch result is the informative one (descriptive, as pre-registered):** with statistics
from a batch of corrupted images, the same E07c weights keep all their clean accuracy (40.5) and
lose nothing beyond it under corruption (+0.2), giving 34.9 mean corruption accuracy: 3.9 points
above E02en, the best per-image model. E02et behaves the same way. So:

- **E07c's fragility comes almost entirely from BatchNorm's running statistics going stale under
  the shift,** not from what the stem learned. Re-estimating the statistics on the shifted data
  removes it.
- That fix needs many images sharing one shift, which is test-time BatchNorm adaptation (Schneider
  et al., 2020; Nado et al., 2020, from memory: check before citing). It is known, not a finding
  of this study.
- **For a model scoring single images, the §19.24 picture stands:** per-image normalisation
  learned in training (E07ci, or divisive normalisation in E02en) gives robustness at about
  half of E07c's clean gain. Normalising per image only at evaluation does not.

### 19.27 Figures (2026-12-19)

`scripts/figures.py` regenerates `figures/` from the saved results:

- `fig1_curves.png`: validation curves at 10% data, both recipes.
- `fig2_paired.png`: paired per-seed differences against E00.
- `fig3_clean_vs_corrupt.png`: clean against mean corruption accuracy per model.
- `fig4_profile.png`: per-corruption gain beyond the clean gain.

Each model keeps one colour in every figure; E00 is grey.

### 19.28 Wrap-up (2026-12-19)

The owner closed the study here. [`REPORT.md`](REPORT.md) is the write-up; the figures are in
`figures/`. The E14 placement question (§19.19-19.21) was left open after a prior-art check
suggested its likely answer is known (pooled global descriptors are more noise-stable than local
ones). Total compute: about 33 Colab units over 27 sessions (`docs/colab-ledger.md`).
