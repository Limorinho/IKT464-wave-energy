"""CNN: ResNet-18 on the full Sentinel-1 patch, estimating ln wave power.

Input: patch [3, 256, 256] = VV dB, VH dB, incidence angle, standardised per channel with the
training-split pixel mean and std (norm_stats.json). Target: ln P_finite, standardised.

Variants (--variant)
  image     ResNet-18 (torchvision, trained from scratch) -> global average pool -> 512 -> head 1
  context   as image, plus a context branch: region (one-hot) and month (sin, cos) -> 32 -> joined
            with the 512 image features before the head. No NORA3 values are used as input.

Training: AdamW (lr 1e-3, weight decay 1e-4), batch 128, one-cycle learning rate schedule,
MSE loss, bf16 mixed precision, augmentation by random flips and 90-degree rotations (wave power
does not depend on the orientation of the patch). The model with the lowest validation loss is
kept (validation checked every epoch).

Usage:  uv run python scripts/train_cnn.py --variant image --epochs 30
Outputs (data/processed/dataset_<name>/)
  models/cnn_<variant>.pt, cnn_<variant>.json (settings, history, scores), predictions/cnn_<variant>.parquet
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torchvision.models import resnet18

from wave_energy.config import DATA_PROCESSED, load_config
from wave_energy.ml import context_features, load_patches, r2, save_predictions, scores


class Net(nn.Module):
    def __init__(self, n_context: int = 0):
        super().__init__()
        self.backbone = resnet18(weights=None, num_classes=1)
        self.backbone.fc = nn.Identity()          # 512 image features
        self.ctx = nn.Sequential(nn.Linear(n_context, 32), nn.ReLU()) if n_context else None
        self.head = nn.Sequential(nn.Linear(512 + (32 if n_context else 0), 128), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(128, 1))

    def forward(self, x, c=None):
        f = self.backbone(x)
        if self.ctx is not None:
            f = torch.cat([f, self.ctx(c)], 1)
        return self.head(f).squeeze(1)


def augment(x):
    if torch.rand(1) < 0.5:
        x = x.flip(3)
    if torch.rand(1) < 0.5:
        x = x.flip(2)
    return torch.rot90(x, int(torch.randint(0, 4, (1,))), (2, 3))


def predict(net, X, C, mean, std, dev, bs=256):
    net.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(X), bs):
            x = (torch.from_numpy(X[i:i + bs]).to(dev).float() - mean) / std
            c = torch.from_numpy(C[i:i + bs]).to(dev) if C is not None else None
            out.append(net(x.contiguous(memory_format=torch.channels_last), c).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["image", "context"], default="image")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--predict-only", action="store_true", help="load the saved model, only write predictions")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = load_config()
    root = DATA_PROCESSED / f"dataset_{cfg['dataset']['name']}"
    (root / "models").mkdir(exist_ok=True)
    tag = f"cnn_{args.variant}"
    d = pd.read_parquet(root / "ml_ready.parquet")
    st = json.loads((root / "norm_stats.json").read_text())
    ym, ys = st["logP_mean"], st["logP_std"]
    dev = "cuda"
    mean = torch.tensor(st["channel_mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(st["channel_std"], device=dev).view(1, 3, 1, 1)

    t0 = time.time()
    sets = {s: d[d.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    X = {s: load_patches(g) for s, g in sets.items()}
    C = {s: context_features(g) if args.variant == "context" else None for s, g in sets.items()}
    y = {s: ((g.logP.to_numpy() - ym) / ys).astype(np.float32) for s, g in sets.items()}
    print(f"loaded {sum(len(x) for x in X.values())} patches in {time.time() - t0:.0f} s", flush=True)

    net = Net(n_context=C["train"].shape[1] if C["train"] is not None else 0).to(dev).to(memory_format=torch.channels_last)
    if args.predict_only:
        net.load_state_dict(torch.load(root / "models" / f"{tag}.pt"))
        for s in ("val", "test"):
            save_predictions(root, tag, sets[s], predict(net, X[s], C[s], mean, std, dev) * ys + ym, split=s)
        print("predictions written")
        return
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(X["train"]) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)
    best, hist = np.inf, []
    n = len(X["train"])
    for epoch in range(args.epochs):
        net.train()
        perm = np.random.permutation(n)
        tl, t1 = 0.0, time.time()
        for i in range(0, n, args.batch):
            b = np.sort(perm[i:i + args.batch])
            x = (torch.from_numpy(X["train"][b]).to(dev, non_blocking=True).float() - mean) / std
            x = augment(x).contiguous(memory_format=torch.channels_last)
            c = torch.from_numpy(C["train"][b]).to(dev) if C["train"] is not None else None
            yt = torch.from_numpy(y["train"][b]).to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = nn.functional.mse_loss(net(x, c).float(), yt)
            loss.backward()
            opt.step()
            sched.step()
            tl += float(loss.detach()) * len(b)
        pv = predict(net, X["val"], C["val"], mean, std, dev)
        vl = float(np.mean((pv - y["val"]) ** 2))
        hist.append({"epoch": epoch + 1, "train_mse": round(tl / n, 4), "val_mse": round(vl, 4),
                     "val_r2": round(r2(y["val"], pv), 3), "seconds": round(time.time() - t1)})
        print(hist[-1], flush=True)
        if vl < best:
            best = vl
            torch.save(net.state_dict(), root / "models" / f"{tag}.pt")
    net.load_state_dict(torch.load(root / "models" / f"{tag}.pt"))
    p = predict(net, X["test"], C["test"], mean, std, dev) * ys + ym
    te = sets["test"]
    best_epoch = min(hist, key=lambda h: h["val_mse"])["epoch"]
    res = {"model": f"ResNet-18 ({args.variant})", "settings": vars(args), "best_epoch": best_epoch,
           "n_train": len(X["train"]), "n_val": len(X["val"]), "n_test": len(te),
           "train_minutes": round((time.time() - t0) / 60, 1), "history": hist,
           "test": scores(te.logP, p),
           "test_by_region": {r: scores(te.logP[m], p[m]) for r in sorted(te.region.unique()) for m in [(te.region == r).to_numpy()]}}
    swell = (te.nora3_hs_swell ** 2 / te.nora3_hs ** 2).to_numpy()
    for lab, m in [("wind_sea_dominated", swell < 0.5), ("swell_dominated", swell > 0.8)]:
        res["test"][lab] = scores(te.logP[m], p[m])
    (root / f"{tag}.json").write_text(json.dumps(res, indent=2))
    save_predictions(root, tag, te, p)
    save_predictions(root, tag, sets["val"], predict(net, X["val"], C["val"], mean, std, dev) * ys + ym, split="val")
    print(json.dumps(res["test"], indent=2))


if __name__ == "__main__":
    main()
