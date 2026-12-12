"""
train_lp_unet.py

Trains LPUNet on on-the-fly synthetic pairs from data/light_pollution/lp_unet (light_pollution/ml/dataset.py).

  mode=background (default): loss = Charbonnier(B_hat, B_true). The true background is
      known exactly for synthetic pairs, and output = input - B_hat.
  mode=residual: loss = Charbonnier on asinh-stretched output vs clean target. Targets
      are very dark (mean ~0.01-0.03), and the stretch keeps faint stars and sky from
      being swamped by bright pixels.

Validation (deterministic synthetic val split), all in grey levels (0-255):
  out_mae  : |output - clean|   (model selection; identity baseline = |input - clean|)
  bg_mae   : |B_hat - B_true|   (background mode; in residual mode it includes noise)
  psnr     : output vs clean

Star detection is NOT used in training; detection metrics are evaluated separately.

Usage:
  python light_pollution/ml/train.py --name bg_base32
  python light_pollution/ml/train.py --name res_base32 --mode residual
  python light_pollution/ml/train.py --name smoke --epochs 1 --steps_per_epoch 20
"""

import os
import sys
import csv
import json
import time
import math
import argparse

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from light_pollution.ml.dataset import LPTorchDataset  # noqa: E402
from light_pollution.ml.unet import LPUNet, count_params  # noqa: E402


def charbonnier(a, b, eps=1e-3):
    return torch.sqrt((a - b) ** 2 + eps ** 2).mean()


def stretch(x, s=0.02):
    return torch.asinh(x / s) / math.asinh(1.0 / s)


def compute_loss(pred, inp, tgt, bg, mode):
    if mode == "background":
        return charbonnier(pred["background"], bg)
    return charbonnier(stretch(pred["output"].clamp(-0.1, 1.1)), stretch(tgt))


@torch.no_grad()
def validate(model, loader, device, mode, amp_dtype):
    model.eval()
    sums = {"loss": 0.0, "out_mae": 0.0, "id_mae": 0.0, "bg_mae": 0.0, "mse": 0.0}
    n = 0
    first = None
    for inp, tgt, bg in loader:
        inp, tgt, bg = inp.to(device), tgt.to(device), bg.to(device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            pred = model(inp)
        pred = {k: v.float() for k, v in pred.items()}
        out = pred["output"].clamp(0, 1)
        b = inp.shape[0]
        sums["loss"] += compute_loss(pred, inp, tgt, bg, mode).item() * b
        sums["out_mae"] += (out - tgt).abs().mean().item() * 255 * b
        sums["id_mae"] += (inp - tgt).abs().mean().item() * 255 * b
        sums["bg_mae"] += (pred["background"] - bg).abs().mean().item() * 255 * b
        sums["mse"] += ((out - tgt) ** 2).mean().item() * b
        n += b
        if first is None:
            first = (inp[:4].cpu(), out[:4].cpu(), tgt[:4].cpu(), pred["background"][:4].cpu(), bg[:4].cpu())
    m = {k: v / n for k, v in sums.items()}
    m["psnr"] = 10 * math.log10(1.0 / max(m.pop("mse"), 1e-12))
    model.train()
    return m, first


def save_preview(first, path):
    """Rows: val patches. Cols: input | output x3 | clean x3 | B_hat | B_true."""
    inp, out, tgt, bh, bt = first

    def u8(t, gain=1.0):
        im = (t.permute(1, 2, 0).numpy() * 255 * gain).clip(0, 255).astype(np.uint8)
        return cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
    rows = [cv2.hconcat([u8(inp[i]), u8(out[i], 3), u8(tgt[i], 3), u8(bh[i]), u8(bt[i])]) for i in range(len(inp))]
    cv2.imwrite(path, cv2.vconcat(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--root", default="data/light_pollution/lp_unet")
    ap.add_argument("--runs_dir", default="ckpt/light_pollution")
    ap.add_argument("--mode", default="background", choices=["background", "residual"])
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps_per_epoch", type=int, default=250)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_steps", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "none"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[args.amp]
    if device.type == "cpu":
        amp_dtype = None
    run_dir = os.path.join(args.runs_dir, args.name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    train_ds = LPTorchDataset(args.root, split="train", seed=args.seed)
    val_ds = LPTorchDataset(args.root, split="val", seed=args.seed)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, num_workers=args.workers,
                          sampler=RandomSampler(train_ds, replacement=True,
                                                num_samples=args.steps_per_epoch * args.batch_size),
                          pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, num_workers=min(4, args.workers),
                        shuffle=False, pin_memory=True)

    model = LPUNet(base=args.base, mode=args.mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total = args.epochs * args.steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup_steps) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)
    start_epoch, best = 0, float("inf")
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]

    print(f"device={device} amp={amp_dtype} mode={args.mode} params={count_params(model)/1e6:.2f}M "
          f"train_patches={len(train_ds)} val_patches={len(val_ds)}")
    log_path = os.path.join(run_dir, "log.csv")
    new_log = not os.path.exists(log_path) or not args.resume
    logf = open(log_path, "w" if new_log else "a", newline="")
    logw = csv.writer(logf)
    if new_log:
        logw.writerow(["epoch", "train_loss", "val_loss", "out_mae", "id_mae", "bg_mae", "psnr", "lr", "sec"])

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        model.train()
        run_loss = 0.0
        for inp, tgt, bg in train_dl:
            inp, tgt, bg = (t.to(device, non_blocking=True) for t in (inp, tgt, bg))
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                pred = model(inp)
            loss = compute_loss({k: v.float() for k, v in pred.items()}, inp, tgt, bg, args.mode)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item()
        train_loss = run_loss / args.steps_per_epoch

        m, first = validate(model, val_dl, device, args.mode, amp_dtype)
        dt = time.time() - t0
        lr = opt.param_groups[0]["lr"]
        logw.writerow([epoch, f"{train_loss:.6f}", f"{m['loss']:.6f}", f"{m['out_mae']:.3f}", f"{m['id_mae']:.3f}",
                       f"{m['bg_mae']:.3f}", f"{m['psnr']:.2f}", f"{lr:.2e}", f"{dt:.1f}"])
        logf.flush()
        is_best = m["out_mae"] < best
        best = min(best, m["out_mae"])
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "epoch": epoch, "best": best, "args": vars(args)}
        torch.save(ck, os.path.join(run_dir, "last.pt"))
        if is_best:
            torch.save(ck, os.path.join(run_dir, "best.pt"))
            save_preview(first, os.path.join(run_dir, "val_preview_best.png"))
        print(f"ep {epoch:3d} | train {train_loss:.5f} | val out_mae {m['out_mae']:.2f} "
              f"(identity {m['id_mae']:.2f}) bg_mae {m['bg_mae']:.2f} psnr {m['psnr']:.2f} | "
              f"{dt:.0f}s{' *' if is_best else ''}", flush=True)
    logf.close()
    print(f"best val out_mae {best:.3f} -> {os.path.join(run_dir, 'best.pt')}")


if __name__ == "__main__":
    main()
