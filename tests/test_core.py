"""Stage 0 checks from SHITViT.md §13 (kernels, tokenizers, backbone, variants)."""

import math

import pytest
import torch
from torch.nn import functional as F

from shitvit.kernels import ResponseBank, analytical_bank, luminance, random_bank
from shitvit.model import count_params, flops_per_image
from shitvit.tokenizers import patchify
from shitvit.variants import VARIANTS, build

torch.set_num_threads(2)


# ---------- kernels ----------

def test_bank_normalisation():
    k, names, groups = analytical_bank()
    assert k.shape == (9, 1, 7, 7)
    assert torch.allclose(k.flatten(1).norm(dim=1), torch.ones(9), atol=1e-5)
    sums = k.flatten(1).sum(1)
    for n, s in zip(names, sums):
        if n == "gaussian":
            assert s > 1.0          # keeps DC
        else:
            assert abs(s) < 1e-5, n
    assert groups.count("gradient") == 3 and groups.count("texture") == 4


def test_random_bank_matches_support_norm_dc():
    a, _, _ = analytical_bank()
    r, _, _ = random_bank(7)
    assert torch.allclose(r.flatten(1).norm(dim=1), torch.ones(9), atol=1e-5)
    assert torch.allclose(r.flatten(1).sum(1), a.flatten(1).sum(1), atol=1e-5)
    from shitvit.kernels import KERNEL_SPECS
    for i, (_, _, size) in enumerate(KERNEL_SPECS):   # zero outside each kernel's native support
        o = (7 - size) // 2
        inside = torch.zeros(7, 7, dtype=torch.bool)
        inside[o:o + size, o:o + size] = True
        assert r[i, 0][~inside].abs().sum() == 0
        assert (r[i, 0][inside] != 0).all()
    assert not torch.allclose(r, random_bank(8)[0])
    assert torch.equal(r, random_bank(7)[0])


def _bank():
    return ResponseBank(*analytical_bank())


def test_constant_image_zero_dc_responses():
    bank = _bank()
    x = torch.full((1, 3, 32, 32), 0.6)
    r = bank.raw(x)[0]
    for i, n in enumerate(bank.names):
        if n == "gaussian":
            assert r[i].std() < 1e-5 and r[i].mean() > 0.5
        else:
            assert r[i].abs().max() < 1e-5, n


def test_edges_and_sobel_orientation():
    bank = _bank()
    x = torch.zeros(1, 3, 32, 32)
    x[..., :, 16:] = 1.0                       # vertical edge: intensity varies along x
    r = bank.raw(x)[0]
    sx, sy = r[bank.names.index("sobel_x")], r[bank.names.index("sobel_y")]
    assert sx.abs().max() > 1.0 and sy.abs().max() < 1e-5
    xt = x.transpose(-1, -2)                   # horizontal edge
    r = bank.raw(xt)[0]
    assert r[bank.names.index("sobel_y")].abs().max() > 1.0
    assert r[bank.names.index("sobel_x")].abs().max() < 1e-5


def test_gabor_orientation_selectivity():
    bank = _bank()
    yy, xx = torch.meshgrid(torch.arange(32.), torch.arange(32.), indexing="ij")
    x = (0.5 + 0.5 * torch.cos(1.8 * xx)).expand(1, 3, 32, 32)  # grating varying along x
    r = bank.raw(x)[0][:, 8:24, 8:24].pow(2).mean((1, 2))
    g0, g90 = r[bank.names.index("gabor_0")], r[bank.names.index("gabor_90")]
    assert g0 > 20 * g90


def test_impulse_response_is_flipped_kernel():
    bank = _bank()
    x = torch.zeros(1, 3, 32, 32)
    x[..., 16, 16] = 1.0
    r = bank.raw(x)[0]
    y = luminance(x)[0, 0, 16, 16]
    # conv2d is cross-correlation: impulse response = kernel rotated 180 degrees
    k = bank.kernels[:, 0].flip(-1, -2) * y
    assert torch.allclose(r[:, 13:20, 13:20], k, atol=1e-6)


def test_fit_stats_standardises():
    bank = _bank()
    x = torch.rand(64, 3, 32, 32)
    bank.fit_stats(x)
    r = bank(x)
    assert torch.allclose(r.mean((0, 2, 3)), torch.zeros(9), atol=1e-4)
    assert torch.allclose(r.std((0, 2, 3)), torch.ones(9), atol=1e-2)


def test_frozen_bank_has_no_parameters():
    assert count_params(_bank()) == 0
    for v in ["E01", "E02", "E03", "E04", "E06", "E06s", "E06t", "E08"]:
        m = build(v, 0, depth=1)
        assert not any("kernels" in n for n, _ in m.named_parameters()), v
    assert any("kernels" in n for n, _ in build("E07", 0, depth=1).named_parameters())


# ---------- tokenizers ----------

def test_patchify_order():
    x = torch.arange(2 * 3 * 8 * 8, dtype=torch.float).view(2, 3, 8, 8)
    p = patchify(x, 4)
    assert p.shape == (2, 4, 48)
    # patch 1 is row 0, col 1; first element = channel 0, pixel (0, 4)
    assert p[0, 1, 0] == x[0, 0, 0, 4]
    assert p[0, 2, 0] == x[0, 0, 4, 0]
    assert p[0, 0, 16] == x[0, 1, 0, 0]


EXPECTED_N = {"E00": 64, "E01": 64, "E02": 64, "E03": 256, "E04": 256, "E05": 256, "E06": 256,
              "E06s": 256, "E06t": 256, "E07": 256, "E08": 640, "E09": 256,
              "E00o": 64, "E02r": 64, "E02t": 64, "E14": 73, "E14r": 73, "E14g": 73,
              "E02e": 64, "E14m": 73, "E02er": 64, "E02et": 64, "E02en": 64, "E02e14": 73,
              "E07c": 64, "E07c0": 64, "E07ci": 64, "E07cn": 64}


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_variant_shapes_metadata_and_backprop(variant):
    m = build(variant, 0, dim=48, depth=2, heads=4)
    tok = m.tokenizer
    x = torch.rand(3, 3, 32, 32)
    t = tok(x)
    assert t.shape == (3, EXPECTED_N[variant], 48)
    assert tok.positions.shape == (EXPECTED_N[variant], 2)
    assert tok.type_ids.shape == (EXPECTED_N[variant],)
    assert tok.num_tokens == EXPECTED_N[variant]
    s = tok.grid ** 2
    if (variant.startswith("E14") or variant == "E02e14"):       # 64 RGB tokens, then one global token per type
        assert (tok.type_ids[:s] == 0).all() and torch.equal(tok.type_ids[s:], torch.arange(1, 10))
        assert (tok.positions[s:] == -1).all()
    # shared position IDs across types, type-major order
    for k in range(0 if (variant.startswith("E14") or variant == "E02e14") else len(tok.type_names)):
        assert torch.equal(tok.positions[k * s:(k + 1) * s], tok.positions[:s])
        assert (tok.type_ids[k * s:(k + 1) * s] == k).all()
    out = m(x)
    assert out.shape == (3, 100) and torch.isfinite(out).all()
    out.sum().backward()
    for n, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n


def test_type_embedding_ablation():
    assert build("E03", 0, depth=1).tokenizer.use_type_embed
    for v in ("E06", "E06s"):
        assert not build(v, 0, depth=1).tokenizer.use_type_embed
        assert not hasattr(build(v, 0, depth=1).tokenizer, "type_embed")
    assert build("E06t", 0, depth=1).tokenizer.use_type_embed
    assert build("E06s", 0, depth=1).tokenizer.shared_proj and build("E06t", 0, depth=1).tokenizer.shared_proj
    assert not build("E06", 0, depth=1).tokenizer.shared_proj


def test_backbone_init_identical_across_variants():
    a = build("E00", 5, depth=2).backbone.state_dict()
    b = build("E08", 5, depth=2).backbone.state_dict()
    for k in a:
        assert torch.equal(a[k], b[k]), k
    c = build("E00", 6, depth=2).backbone.state_dict()
    assert not torch.equal(a["head.weight"], c["head.weight"])


def test_response_tokens_use_whole_image_conv():
    """A filter token's content must depend on pixels across the patch boundary (no artificial
    patch boundaries): change a pixel just outside patch (0,0) and its gradient token changes."""
    m = build("E03", 0, dim=32, depth=1, heads=2).eval()
    x = torch.rand(1, 3, 32, 32)
    x2 = x.clone()
    x2[..., 1, 4] += 0.5                         # column 4 belongs to patch (0,1)
    t1, t2 = m.tokenizer(x), m.tokenizer(x2)
    s = m.tokenizer.grid ** 2
    assert torch.allclose(t1[0, 0], t2[0, 0])            # RGB token of patch (0,0) unchanged
    assert not torch.allclose(t1[0, s], t2[0, s])        # gradient token of patch (0,0) changed


def test_flops_matches_doc_ratio():
    # §7: moving from 65 to 257 tokens at D=192 is roughly 4.58x
    r = flops_per_image(256, 192, 6) / flops_per_image(64, 192, 6)
    assert math.isclose(r, 4.58, rel_tol=0.01)


def test_attention_capture_matches_sdpa():
    m = build("E03", 0, dim=32, depth=2, heads=2).eval()
    x = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        a = m(x)
        m.set_capture(True)
        b = m(x)
    maps = m.attention_maps()
    assert torch.allclose(a, b, atol=1e-5)
    assert maps[0].shape == (2, 2, 257, 257)
    assert torch.allclose(maps[0].sum(-1), torch.ones(2, 2, 257), atol=1e-5)


# E08 (shared projection over single-kernel inputs) tells kernels apart only through the type
# embedding, initialised at std 0.02 against token std ~0.6, so it learns much more slowly at
# first: 100 steps reached loss ~1.15 versus ~0.03 with separate projections (2026-12-07).
# That is a property of the ChannelViT-style design (and a confound to report), not a bug.
OVERFIT_LIMIT = {"E08": 1.6}


@pytest.mark.parametrize("variant", ["E00", "E02", "E03", "E05", "E08"])
def test_overfit_small_batch(variant):
    torch.manual_seed(0)
    m = build(variant, 0, dim=64, depth=2, heads=4)
    x, y = torch.rand(16, 3, 32, 32), torch.arange(16)
    m.tokenizer.fit(x)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0)
    for _ in range(100):
        loss = F.cross_entropy(m(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < OVERFIT_LIMIT.get(variant, 0.1), loss.item()


def test_overlap_tokenizer_receptive_field():
    """E00o's token for patch (1,1) (pixels 4-7) sees pixels 1-10, like a fused token whose 7x7
    filters reach 3 pixels past the patch; pixel 0 and 11 are outside it."""
    tok = build("E00o", 0, dim=16, depth=1, heads=2).tokenizer
    x = torch.rand(1, 3, 32, 32)
    base = tok(x)[0, 9]                                   # row 1, col 1 of the 8x8 grid
    def changed(r, c):
        y = x.clone(); y[0, :, r, c] += 0.5
        return not torch.allclose(tok(y)[0, 9], base)
    assert changed(1, 1) and changed(10, 10) and changed(5, 1)
    assert not changed(0, 5) and not changed(11, 5) and not changed(5, 11)


def test_e02e_stats_match_e14_cells():
    """E02e fuses exactly E14's per-cell evidence: an 8x8 pool cell of a 32x32 map is one 4x4 patch."""
    from shitvit.variants import build
    torch.manual_seed(0)
    x = torch.rand(2, 3, 32, 32)
    e02e, e14 = build("E02e", 0).tokenizer, build("E14", 0).tokenizer
    e02e.fit(x)
    e14.fit(x)
    r = e14.bank(x)
    want = torch.cat([F.adaptive_avg_pool2d(r, 8).flatten(2),
                      F.adaptive_avg_pool2d(r.abs(), 8).flatten(2)], 1).transpose(1, 2)
    assert torch.allclose(e02e.patch_stats(e02e.bank(x)), want, atol=1e-6)
    assert e02e.proj.in_features == 48 + 18
    assert build("E14m", 0).tokenizer.g_weight.shape[1] == 64


def test_fused_embed_swap_equals_forward():
    from shitvit.variants import build
    torch.manual_seed(0)
    x = torch.rand(2, 3, 32, 32)
    for v in ("E02", "E02e", "E02en", "E02e14", "E14", "E14m"):
        t = build(v, 0).tokenizer.eval()
        t.fit(x)
        assert torch.equal(t.embed(x, x), t(x))


def test_swap_modes_agree_on_identical_inputs():
    """shitvit.swap: with the same image on both sides every mode reproduces the plain forward."""
    from shitvit.swap import top1
    from shitvit.variants import build
    torch.manual_seed(0)
    m = build("E02", 0).eval()
    x = torch.randint(0, 256, (16, 3, 32, 32), dtype=torch.uint8)
    m.tokenizer.fit(x.float() / 255)
    y = m(x.float() / 255).argmax(1)          # labels = the model's own predictions
    dev = torch.device("cpu")
    for mode in ("r", "m", "d"):
        assert top1(m, x, x, y, dev, mode) == 1.0
    assert top1(m, x, x.flip(0), y, dev, "r") < 1.0


def test_swap2_modes_agree_on_identical_inputs():
    from shitvit.swap2 import top1
    from shitvit.variants import build
    torch.manual_seed(0)
    x = torch.randint(0, 256, (16, 3, 32, 32), dtype=torch.uint8)
    dev = torch.device("cpu")
    for v in ("E02e", "E14", "E02en", "E02e14", "E02et"):
        m = build(v, 0).eval()
        m.tokenizer.fit(x.float() / 255)
        y = m(x.float() / 255).argmax(1)
        assert top1(m, x, x, y, dev, "r") == 1.0, v
        assert top1(m, x, x, y, dev, "rel") == 1.0, v


def test_stemrel_identity_on_clean():
    from shitvit.stemrel import top1
    from shitvit.variants import build
    torch.manual_seed(0)
    x = torch.randint(0, 256, (16, 3, 32, 32), dtype=torch.uint8)
    dev = torch.device("cpu")
    for v in ("E07c", "E07c0", "E07ci", "E07cn"):
        m = build(v, 0).eval()
        y = m(x.float() / 255).argmax(1)
        assert top1(m, x, x, y, dev, False) == 1.0, v
        assert top1(m, x, x, y, dev, True) == 1.0, v


def test_divnorm_runs_in_float32_under_autocast():
    # 2026-12-13: under fp16 autocast DivNorm's backward overflowed and E07cn never trained.
    from shitvit.tokenizers import DivNorm
    x = torch.rand(2, 4, 8, 8).to(torch.bfloat16).requires_grad_()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        y = DivNorm()(x)
    assert y.dtype == torch.float32
    y.sum().backward()
    assert torch.isfinite(x.grad.float()).all()
    # a near-dead channel: gradients stay finite and well inside fp16 range once cast back
    z = torch.zeros(1, 1, 8, 8); z[0, 0, 0, 0] = 1e-4
    z.requires_grad_()
    (DivNorm()(z) * torch.randn(1, 1, 8, 8)).sum().backward()
    assert torch.isfinite(z.grad).all()


def test_eval_bn_modes():
    from shitvit.corrupt import set_bn_eval
    from torch import nn
    torch.manual_seed(0)
    bn = nn.BatchNorm2d(4); bn.weight.data.uniform_(0.5, 2); bn.bias.data.normal_()
    bn.running_mean.normal_(); bn.running_var.uniform_(0.5, 2)
    x = torch.randn(3, 4, 8, 8) * 3 + 1
    m = nn.Sequential(bn).eval(); rm = bn.running_mean.clone()
    assert set_bn_eval(m, "running") == 0
    assert set_bn_eval(m, "image") == 1
    y = m(x)
    ref = (x - x.mean((2, 3), keepdim=True)) / (x.var((2, 3), unbiased=False, keepdim=True) + bn.eps).sqrt()
    assert torch.allclose(y, ref * bn.weight.view(1, -1, 1, 1) + bn.bias.view(1, -1, 1, 1), atol=1e-5)
    assert torch.allclose(m(x[:1]), y[:1], atol=1e-5)         # per image: independent of the batch
    m2 = nn.Sequential(bn).eval(); set_bn_eval(m2, "batch"); m2(x)
    assert torch.equal(bn.running_mean, rm)                   # batch mode does not update running stats
    e = build("E07c", 0).eval()
    assert set_bn_eval(e, "image") == 3 and torch.isfinite(e(torch.rand(2, 3, 32, 32))).all()
