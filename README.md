# SHITViT

**Speculative Heterogeneous Input Tokenization for Vision Transformers**: a small, controlled
study of whether fixed filter responses help a from-scratch ViT more as their own tokens than
fused into the patch tokens. They don't. Read [**REPORT.md**](REPORT.md) for the results.

- [`REPORT.md`](REPORT.md): the write-up (results, what is known, limitations).
- [`SHITViT.md`](SHITViT.md): the original proposal (§1-18) and the full lab notebook (§19),
  with each experiment's expected readings written and committed before it ran.
- [`figures/`](figures): the four summary figures (`python scripts/figures.py`).
- `shitvit/`: tokenizers, ViT, training loop, corruption and intervention tests.
  Tests: `python -m pytest`.
- `results/colab/`: every result set (metrics, per-example predictions, environment and code
  revision); `jobs/`: the exact job behind each; `scripts/archive/`: the analysis behind each
  section; `docs/colab-ledger.md`: compute spent per session.

Runs on torch 2.2 (CPU, for tests) up to current torch on a Colab T4.
