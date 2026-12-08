"""Training-loop checks: augmentation, splits, and resume reproducing an uninterrupted run."""

import json

import pytest
import torch

from shitvit.data import augment, fake_cifar, make_splits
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
    x = torch.rand(64, 3, 32, 32)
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


def test_resume_matches_uninterrupted(tmp_path):
    main(COMMON + ["--out", str(tmp_path / "a")])
    # interrupted: --max-minutes 1e-9 stops (after an eval + checkpoint) on the first step
    main(COMMON + ["--out", str(tmp_path / "b"), "--ckpt", str(tmp_path / "ck"), "--max-minutes", "1e-9"])
    first = json.loads((tmp_path / "b" / "summary.json").read_text())
    assert first["steps_done"] < 12 and not first["complete"]
    main(COMMON + ["--out", str(tmp_path / "b"), "--ckpt", str(tmp_path / "ck")])
    a = json.loads((tmp_path / "a" / "summary.json").read_text())["final"]
    b = json.loads((tmp_path / "b" / "summary.json").read_text())["final"]
    assert b["step"] == a["step"] == 12
    assert abs(a["val_loss"] - b["val_loss"]) < 1e-5, (a["val_loss"], b["val_loss"])
