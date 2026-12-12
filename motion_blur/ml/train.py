"""
Examples
  python -m ml.train --data synthetic --preset small --iters 60000 --out runs/nafnet_small
  python -m ml.train --data sharp_folder --train-dir data/sharp --preset base --iters 100000
  python -m ml.train --data prepared --prepared-dir prepared --preset small --iters 80000 --amp
  python -m ml.train --data paired --train-blur d/blur --train-sharp d/sharp --val-blur v/blur --val-sharp v/sharp
  python -m ml.train ... --resume runs/nafnet_small/last.pt
"""
import argparse, copy, csv, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from ml.nafnet import build_nafnet
from ml.dataset import build_datasets
from ml.losses import DeblurLoss, psnr


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["synthetic", "sharp_folder", "paired", "prepared"], default="synthetic")
    ap.add_argument("--prepared-dir", help="output folder of data_prep.build_dataset (use with --data prepared)")
    ap.add_argument("--pair-repeat", type=int, default=3, help="repeat fixed pairs this many times per epoch (prepared)")
    ap.add_argument("--synthetic-frac", type=float, default=0.25, help="extra on-the-fly synthetic star fields, fraction of epoch-len")
    ap.add_argument("--train-dir"); ap.add_argument("--val-dir")
    ap.add_argument("--train-blur"); ap.add_argument("--train-sharp")
    ap.add_argument("--val-blur"); ap.add_argument("--val-sharp")
    ap.add_argument("--preset", default="small", choices=["tiny", "small", "base", "large"])
    ap.add_argument("--in-ch", type=int, default=1)
    ap.add_argument("--patch", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--iters", type=int, default=60000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-7)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--fft-weight", type=float, default=0.1)
    ap.add_argument("--star-weight", type=float, default=2.0)
    ap.add_argument("--epoch-len", type=int, default=100000)
    ap.add_argument("--val-size", type=int, default=64)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/nafnet")
    ap.add_argument("--resume", default=None)
    return ap.parse_args()


def infinite(loader):
    while True:
        yield from loader


@torch.no_grad()
def validate(model, loader, dev):
    model.eval()
    vals = [psnr(model(b.to(dev)), s.to(dev)) for b, s in loader]
    model.train()
    return float(np.mean(vals))


def main():
    a = get_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    model = build_nafnet(a.preset, a.in_ch).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    print(f"{a.preset}: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params on {dev}")

    train_ds, val_ds = build_datasets(a)
    tl = DataLoader(train_ds, a.batch, shuffle=True,
                    num_workers=a.workers, drop_last=True, pin_memory=dev == "cuda", persistent_workers=a.workers > 0)
    vl = DataLoader(val_ds, a.batch, shuffle=False, num_workers=min(a.workers, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.9), weight_decay=a.wd)
    crit = DeblurLoss(a.fft_weight, a.star_weight)

    use_bf16 = a.amp and dev == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    use_fp16 = a.amp and dev == "cuda" and not use_bf16
    scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    it, best = 0, -1.0
    if a.resume:
        ck = torch.load(a.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["raw"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        it, best = ck["it"], ck["best"]
        print(f"resumed from it={it}, best PSNR={best:.2f}")

    def lr_at(i):
        if i < a.warmup:
            return a.lr * (i + 1) / a.warmup
        t = (i - a.warmup) / max(a.iters - a.warmup, 1)
        return a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + math.cos(math.pi * t))

    def save(name):
        torch.save({"raw": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "it": it, "best": best,
                    "cfg": {"preset": a.preset, "in_ch": a.in_ch}}, out / name)

    json.dump(vars(a), open(out / "args.json", "w"), indent=2)
    log = csv.writer(open(out / "log.csv", "a", newline=""))
    data_iter, run_loss, t0 = infinite(tl), 0.0, time.time()
    pbar = tqdm(total=a.iters, initial=it, desc="train")
    model.train()
    while it < a.iters:
        blur, sharp = (x.to(dev, non_blocking=True) for x in next(data_iter))
        for g in opt.param_groups:
            g["lr"] = lr_at(it)
        with torch.autocast(dev, dtype=amp_dtype, enabled=use_bf16 or use_fp16):
            pred = model(blur)
        loss = crit(pred, sharp)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        scaler.step(opt); scaler.update()

        with torch.no_grad():
            d = min(a.ema, (1 + it) / (10 + it))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(pm.detach(), alpha=1 - d)

        it += 1; run_loss += loss.item(); pbar.update(1)
        if it % 100 == 0:
            pbar.set_postfix(loss=f"{run_loss/100:.4f}", lr=f"{lr_at(it):.1e}"); run_loss = 0.0
        if it % a.val_every == 0 or it == a.iters:
            v = validate(ema, vl, dev)
            log.writerow([it, round(time.time() - t0), f"{v:.3f}"])
            tqdm.write(f"it {it}: val PSNR (EMA) {v:.2f} dB  [best {max(best, v):.2f}]")
            if v > best:
                best = v; save("best.pt")
            save("last.pt")
    print("done. best val PSNR", best)


if __name__ == "__main__":
    main()
