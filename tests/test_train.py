"""Training-loop checks: augmentation, splits, and resume reproducing an uninterrupted run."""

import json

import pytest
import torch

from shitvit.data import augment, augment_strong, fake_cifar, make_splits
from shitvit.train import main

COMMON = ["--variant", "E03", "--fake", "600", "--steps", "12", "--eval-every", "6", "--batch", "32",
          "--dim", "32", "--depth", "1", "--heads", "2"]


def test_splits_nested_stratified_disjoint():
    _, y = fake_cifar(3000)
    s = make_splits(y, split_seed=0, val_per_class=5)
    val = set(s["val"])
    assert len(val) == 500
    prev = set()
    for k in ["0.05", "0.10", "0.25", "0.50", "1.00"]:
        cur = set(s["train"][k])
        assert prev <= cur and not (cur & val)
        counts = torch.bincount(y[list(cur)], minlength=100)
        assert counts.max() - counts.min() <= 1          # stratified
        prev = cur
    assert make_splits(y, split_seed=0, val_per_class=5) == s
    assert make_splits(y, split_seed=1, val_per_class=5)["val"] != s["val"]


@pytest.mark.parametrize("mode", ["reflect", "zero"])
def test_augment_crop_flip_geometry(mode):
    x = torch.rand(64, 3, 32, 32) + 0.01     # strictly positive: an exact 0 would read as black border
    g = torch.Generator().manual_seed(0)
    out = augment(x, g, pad_mode=mode)
    assert out.shape == x.shape
    # every output is a shifted (possibly flipped) window of the padded input
    xp = torch.nn.functional.pad(x, (4, 4, 4, 4), **({"mode": "reflect"} if mode == "reflect" else {}))
    if mode == "reflect":
        assert (out != 0).all()                       # no black border under reflect padding
    for i in range(8):
        ok = any(torch.equal(out[i], w) or torch.equal(out[i], w.flip(-1))
                 for oy in range(9) for ox in range(9) for w in [xp[i, :, oy:oy + 32, ox:ox + 32]])
        assert ok


@pytest.mark.parametrize("aug", [[], ["--aug", "strong", "--mixup", "0.8"]], ids=["weak", "strong"])
def test_resume_matches_uninterrupted(tmp_path, aug):
    main(COMMON + aug + ["--out", str(tmp_path / "a")])
    # interrupted: --max-minutes 1e-9 stops (after an eval + checkpoint) on the first step
    main(COMMON + aug + ["--out", str(tmp_path / "b"), "--ckpt", str(tmp_path / "ck"), "--max-minutes", "1e-9"])
    first = json.loads((tmp_path / "b" / "summary.json").read_text())
    assert first["steps_done"] < 12 and not first["complete"]
    main(COMMON + aug + ["--out", str(tmp_path / "b"), "--ckpt", str(tmp_path / "ck")])
    a = json.loads((tmp_path / "a" / "summary.json").read_text())["final"]
    b = json.loads((tmp_path / "b" / "summary.json").read_text())["final"]
    assert b["step"] == a["step"] == 12
    assert abs(a["val_loss"] - b["val_loss"]) < 1e-5, (a["val_loss"], b["val_loss"])


def test_augment_strong_is_edge_free():
    """Reflection fill and colour jitter only: on a constant image the output stays constant
    per image (no border, no paste edge), and values stay in [0, 1]."""
    x = torch.full((16, 3, 32, 32), 0.5)
    x[:, 0] = 0.7
    out = augment_strong(x, torch.Generator().manual_seed(0))
    assert out.shape == x.shape and out.min() >= 0 and out.max() <= 1
    flat = out.flatten(2)
    assert (flat.max(2).values - flat.min(2).values).max() < 1e-5
    # on natural-ish input it changes the image
    y = torch.rand(16, 3, 32, 32)
    assert not torch.allclose(augment_strong(y, torch.Generator().manual_seed(1)), y)


def test_save_weights_roundtrip(tmp_path):
    """--save-weights writes a CPU state_dict that loads strictly into a freshly built model."""
    from shitvit.variants import build
    main(COMMON + ["--out", str(tmp_path / "w"), "--save-weights"])
    s = torch.load(tmp_path / "w" / "model.pt", weights_only=False)
    assert s["step"] == 12 and s["variant"] == s["args"]["variant"]
    assert all(v.device.type == "cpu" for v in s["model"].values())
    a = s["args"]
    model = build(a["variant"], a["seed"], dim=a["dim"], depth=a["depth"], heads=a["heads"])
    model.load_state_dict(s["model"], strict=True)


def test_corrupt_eval_on_fake_c(tmp_path):
    """shitvit.corrupt scores saved models on a tiny fake CIFAR-100-C and writes per-severity results."""
    import numpy as np
    from shitvit.corrupt import main as corrupt_main
    main(COMMON + ["--out", str(tmp_path / "run" / "E03_x"), "--save-weights"])
    c = tmp_path / "C"
    c.mkdir()
    rng = np.random.default_rng(0)
    np.save(c / "labels.npy", np.tile(rng.integers(0, 100, 20), 5).astype(np.uint8))
    for name in ("gaussian_noise", "spatter"):
        np.save(c / f"{name}.npy", rng.integers(0, 256, (100, 32, 32, 3)).astype(np.uint8))
    corrupt_main(["--models", str(tmp_path / "run" / "**" / "model.pt"), "--c-dir", str(c),
                  "--out", str(tmp_path / "out"), "--fake", "1"])
    r = json.loads((tmp_path / "out" / "E03_x" / "corrupt.json").read_text())
    assert set(r["top1"]) == {"gaussian_noise", "spatter"} and len(r["top1"]["spatter"]) == 5
    assert r["n_standard"] == 1 and r["mean_extra_top1"] is not None
    h = np.load(tmp_path / "out" / "E03_x" / "corrupt_hits.npz")
    assert len(np.unpackbits(h["gaussian_noise"])[:100]) == 100
