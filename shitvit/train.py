"""Train one variant on one data fraction with one seed. Writes to --out:

  config.json      every argument, the split manifest digest, parameter/token/FLOP counts
  metrics.jsonl    one line per evaluation (appended, survives resume)
  summary.json     final and best validation metrics, throughput, peak memory, environment
  manifest.json    the split indices actually used (val + this training subset)

Checkpoints (model, optimizer, scheduler, scaler, step, RNG states) go to --ckpt, outside the
results directory; a rerun with the same --ckpt resumes from the latest one.

Budget: --epochs E (fixed-epoch protocol) or --steps S (matched-steps protocol, §19.2.2).
The official test set is only touched with --test (§14: after the protocol is fixed).

Example (local CPU smoke, synthetic data):
  .venv/bin/python -m shitvit.train --variant E03 --fake 512 --steps 20 --eval-every 10 \
      --dim 64 --depth 2 --heads 4 --out work/smoke
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from . import __version__
from .data import augment, augment_strong, fake_cifar, load_cifar100, make_splits, manifest_digest
from .model import count_params, flops_per_image
from .variants import VARIANTS, build


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", required=True, choices=list(VARIANTS))
    p.add_argument("--frac", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--filter-seed", type=int, default=1234)
    b = p.add_mutually_exclusive_group(required=True)
    b.add_argument("--epochs", type=int)
    b.add_argument("--steps", type=int)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=float, default=0.05, help="fraction of total steps")
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--drop-path", type=float, default=0.0)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--aug", default="weak", choices=["weak", "strong"],
                   help="weak: padded crop + flip; strong: data.augment_strong (edge-free)")
    p.add_argument("--mixup", type=float, default=0.0, help="mixup Beta(a, a); 0 disables")
    p.add_argument("--pad-mode", default="reflect", choices=["reflect", "zero"],
                   help="crop padding; zero creates artificial edges in filter channels (§19.4)")
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--eval-every", type=int, default=0,
                   help="steps between evaluations (0: once per pass over the subset)")
    p.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    p.add_argument("--data", default="data")
    p.add_argument("--fake", type=int, default=0, help="use N synthetic images instead of CIFAR")
    p.add_argument("--out", required=True)
    p.add_argument("--ckpt", default="")
    p.add_argument("--test", action="store_true", help="also evaluate the official test set")
    p.add_argument("--save-weights", action="store_true",
                   help="write the final model weights (fp32 state_dict) to OUT/model.pt for later evaluation")
    p.add_argument("--max-minutes", type=float, default=0, help="stop cleanly after this long")
    return p.parse_args(argv)


def pick_precision(req: str, dev: torch.device) -> str:
    if dev.type != "cuda":
        return "fp32"
    if req != "auto":
        return req
    return "bf16" if torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8 else "fp16"


def make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):      # torch < 2.3
        return torch.cuda.amp.GradScaler(enabled=enabled)


def param_groups(model, wd):
    decay, no = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        skip = p.ndim <= 1 or n.endswith((".pos", ".type_embed", ".cls"))
        (no if skip else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no, "weight_decay": 0.0}]


@torch.no_grad()
def evaluate(model, x_u8, y, dev, autocast, batch=1000, bins=15, preds=False):
    """Validation metrics; with preds=True also returns per-example top-5 class indices and
    top-1 confidence (for paired comparisons between models, §11)."""
    model.eval()
    loss = top1 = top5 = 0.0
    confs, hits, tops = [], [], []
    for i in range(0, len(y), batch):
        xb = x_u8[i:i + batch].to(dev).float().div_(255)
        yb = y[i:i + batch].to(dev)
        with autocast():
            logits = model(xb).float()
        loss += F.cross_entropy(logits, yb, reduction="sum").item()
        t5 = logits.topk(5, 1).indices
        top1 += (t5[:, 0] == yb).sum().item()
        top5 += (t5 == yb[:, None]).any(1).sum().item()
        tops.append(t5)
        pr = logits.softmax(1)
        c, pred = pr.max(1)
        confs.append(c)
        hits.append((pred == yb).float())
    n = len(y)
    c, h = torch.cat(confs), torch.cat(hits)
    edges = torch.linspace(0, 1, bins + 1, device=c.device)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (c > lo) & (c <= hi)
        if m.any():
            ece += m.float().mean().item() * abs(c[m].mean().item() - h[m].mean().item())
    model.train()
    out = {"loss": loss / n, "top1": top1 / n, "top5": top5 / n, "ece": ece}
    if preds:
        out["_top5"] = torch.cat(tops).short().cpu()
        out["_conf"] = c.half().cpu()
    return out


def main(argv=None):
    a = parse(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prec = pick_precision(a.precision, dev)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(prec)
    autocast = lambda: torch.autocast(device_type=dev.type, dtype=amp_dtype or torch.float32,  # noqa: E731
                                      enabled=amp_dtype is not None)
    scaler = make_scaler(prec == "fp16")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # ----- data -----
    if a.fake:
        x_all, y_all = fake_cifar(a.fake)
        val_per_class = max(1, a.fake // 1000)
    else:
        x_all, y_all = load_cifar100(a.data, train=True)
        val_per_class = 50
    split = make_splits(y_all, a.split_seed, val_per_class)
    key = f"{a.frac:.2f}"
    if key not in split["train"]:
        raise SystemExit(f"--frac must be one of {list(split['train'])}")
    tr_idx = torch.tensor(split["train"][key])
    va_idx = torch.tensor(split["val"])
    digest = manifest_digest(split)
    (out / "manifest.json").write_text(json.dumps({"split_seed": a.split_seed, "digest": digest,
                                                   "frac": key, "val": split["val"],
                                                   "train": split["train"][key]}))
    x_tr, y_tr = x_all[tr_idx].to(dev), y_all[tr_idx].to(dev)
    x_va, y_va = x_all[va_idx], y_all[va_idx]
    n_tr = len(tr_idx)
    steps_per_pass = n_tr // a.batch
    total = a.steps if a.steps else a.epochs * steps_per_pass
    eval_every = a.eval_every or steps_per_pass
    warm = max(1, int(a.warmup * total))

    # ----- model -----
    model = build(a.variant, a.seed, a.dim, a.depth, a.heads, filter_seed=a.filter_seed,
                  drop_path=a.drop_path).to(dev)
    model.tokenizer.fit(x_tr.float().div(255))   # response statistics from the training subset only
    opt = torch.optim.AdamW(param_groups(model, a.wd), lr=a.lr, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    n_tok = model.tokenizer.num_tokens
    info = {
        "variant": a.variant, "description": VARIANTS[a.variant], "args": vars(a),
        "precision": prec, "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else platform.processor() or "cpu",
        "torch": torch.__version__, "shitvit": __version__, "split_digest": digest,
        "n_train": n_tr, "n_val": len(va_idx), "steps_total": total, "steps_per_pass": steps_per_pass,
        "tokens": n_tok, "type_names": model.tokenizer.type_names,
        "params_total": count_params(model), "params_tokenizer": count_params(model.tokenizer),
        "params_backbone": count_params(model.backbone),
        "macs_per_image_blocks": flops_per_image(n_tok, a.dim, a.depth),
    }
    (out / "config.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in ("variant", "precision", "device", "n_train", "steps_total", "tokens",
                                           "params_total", "params_tokenizer")}), flush=True)

    # ----- resume -----
    step, train_time, seen = 0, 0.0, 0
    ck = Path(a.ckpt) / "last.pt" if a.ckpt else None
    gen = torch.Generator(device=dev).manual_seed(a.seed * 7919 + 17)        # augmentation
    order_gen = torch.Generator().manual_seed(a.seed * 104729 + 3)          # batch order
    if ck and ck.exists():
        s = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"]); scaler.load_state_dict(s["scaler"])
        step, train_time, seen = s["step"], s["train_time"], s["seen"]
        gen.set_state(s["gen"].cpu())
        torch.set_rng_state(s["cpu_rng"].cpu())
        if dev.type == "cuda":
            torch.cuda.set_rng_state(s["cuda_rng"].cpu())
        print(f"resumed at step {step}", flush=True)

    def save():
        if not ck:
            return
        ck.parent.mkdir(parents=True, exist_ok=True)
        tmp = ck.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "step": step, "train_time": train_time, "seen": seen,
                    "gen": gen.get_state(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if dev.type == "cuda" else None}, tmp)
        os.replace(tmp, ck)

    # ----- train -----
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    model.train()
    perm, pos = None, steps_per_pass                 # force a fresh permutation at start
    # Batch order is a pure function of (seed, pass): on resume, replay the fresh generator to
    # the current pass rather than restoring its state.
    passes_done, pos_in_pass = divmod(step, steps_per_pass)
    for _ in range(passes_done):
        torch.randperm(n_tr, generator=order_gen)
    if pos_in_pass:
        perm, pos = torch.randperm(n_tr, generator=order_gen).to(dev), pos_in_pass
    run_loss, run_n, best, rec = 0.0, 0, None, None
    log = open(out / "metrics.jsonl", "a")
    timing_skip = 10                                  # exclude warm-up steps from throughput
    t_mark = None
    while step < total:
        if pos >= steps_per_pass:
            perm, pos = torch.randperm(n_tr, generator=order_gen).to(dev), 0
        bi = perm[pos * a.batch:(pos + 1) * a.batch]
        pos += 1
        if a.aug == "strong":
            xb = augment_strong(x_tr[bi].float().div_(255), gen)
        else:
            xb = augment(x_tr[bi].float().div_(255), gen, pad_mode=a.pad_mode)
        yb = y_tr[bi]
        lam = None
        if a.mixup > 0:   # lambda from (seed, step) alone, so resuming needs no extra state
            import numpy as np
            lam = float(np.random.default_rng([a.seed, step]).beta(a.mixup, a.mixup))
            mp = torch.rand(len(bi), generator=gen, device=dev).argsort()   # pattern proven on CUDA
            xb = lam * xb + (1 - lam) * xb[mp]
        if step == timing_skip or (t_mark is None and step > timing_skip):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_mark = time.time()
        with autocast():
            logits = model(xb).float()
            loss = F.cross_entropy(logits, yb, label_smoothing=a.label_smoothing)
            if lam is not None:
                loss = lam * loss + (1 - lam) * F.cross_entropy(logits, yb[mp], label_smoothing=a.label_smoothing)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if a.clip:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        seen += len(bi)
        if step % 25 == 0 or step % eval_every == 0 or step == total:   # .item() syncs: sample it
            v = loss.item()
            if not math.isfinite(v):
                print(f"non-finite loss at step {step}; stopping", flush=True)
                break
            # GradScaler halves its scale on every skipped (non-finite-gradient) step. A healthy
            # run stays near 2^10-2^16; below 2^-8 means essentially every step since the start
            # (or a long run of them) was skipped: the model is not training. Fail loudly.
            if scaler.is_enabled() and scaler.get_scale() < 2.0 ** -8:
                print(f"loss scale collapsed to {scaler.get_scale():.3g} at step {step}: optimizer "
                      "steps are being skipped (non-finite gradients); stopping", flush=True)
                raise SystemExit(3)
            run_loss, run_n = run_loss + v, run_n + 1
        last = step == total
        timeout = a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes
        if step % eval_every == 0 or last or timeout:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            now = time.time()
            if t_mark is not None:
                train_time += now - t_mark
            m = evaluate(model, x_va, y_va, dev, autocast, preds=last or bool(timeout))
            if "_top5" in m:                                  # per-example, final eval only
                import numpy as np
                np.savez_compressed(out / "val_preds.npz", top5=m.pop("_top5").numpy(),
                                    conf=m.pop("_conf").numpy(), label=y_va.cpu().numpy().astype("int16"),
                                    step=step)
            rec = {"step": step, "pass": round(step / steps_per_pass, 3), "seen": seen,
                   "train_loss": run_loss / max(run_n, 1), "val_loss": m["loss"], "val_top1": m["top1"],
                   "val_top5": m["top5"], "val_ece": m["ece"], "lr": sched.get_last_lr()[0],
                   "train_secs": round(train_time, 2), "wall_secs": round(now - t_start, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"step {step}/{total} pass {rec['pass']:.2f} loss {rec['train_loss']:.3f} "
                  f"val {m['loss']:.3f} top1 {m['top1']:.4f} top5 {m['top5']:.4f}", flush=True)
            if best is None or m["top1"] > best["val_top1"]:
                best = rec
            run_loss, run_n = 0.0, 0
            save()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_mark = time.time()
            if timeout:
                print("max-minutes reached; stopping", flush=True)
                break
    log.close()

    timed_steps = step - min(step, timing_skip)
    summary = {
        "variant": a.variant, "frac": key, "seed": a.seed, "steps_done": step, "steps_total": total,
        "complete": step >= total, "final": rec, "best": best,
        "train_secs": round(train_time, 2),
        "imgs_per_sec": round(timed_steps * a.batch / train_time, 1) if train_time else None,
        "secs_per_100pct_epoch": round(45000 / (timed_steps * a.batch / train_time), 2) if train_time and timed_steps else None,
        "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev.type == "cuda" else None,
        "precision": prec, "device": info["device"], "torch": torch.__version__,
    }
    if a.test and not a.fake:
        xt, yt = load_cifar100(a.data, train=False)
        summary["test"] = evaluate(model, xt, yt, dev, autocast)
    if a.save_weights and step >= total:
        torch.save({"variant": a.variant, "args": vars(a), "step": step,
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, out / "model.pt")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("SUMMARY " + json.dumps({k: summary[k] for k in ("variant", "frac", "steps_done", "imgs_per_sec",
                                                           "secs_per_100pct_epoch", "peak_mem_mb")}), flush=True)


if __name__ == "__main__":
    main()
