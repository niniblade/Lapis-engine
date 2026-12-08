import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from .dataset import Positions
from .model import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/processed"],
                    help="one or more processed dirs (e.g. human data + Stockfish-labelled data)")
    ap.add_argument("--weights", type=float, nargs="+", default=None,
                    help="sampling weight per --data dir: each dir contributes "
                         "round(weight * its positions) samples per epoch (>1 oversamples a "
                         "small DAgger shard, <1 downsamples). Default: every dir once")
    ap.add_argument("--val-data", nargs="+", default=None,
                    help="fixed validation dirs: when given, ALL of --data trains and these "
                         "dirs are the holdout (default: tail 5%% of each --data dir is val)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--vw", type=float, default=1.0, help="weight of the value loss")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--init", default=None, help="checkpoint to start from (fine-tuning)")
    ap.add_argument("--sched", choices=["onecycle", "cosine", "const"], default="onecycle",
                    help="LR schedule stepped every batch: onecycle (default: warm-up + decay), "
                         "cosine (anneal to ~0; gentler for fine-tuning from --init), "
                         "const (no decay)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--ckpt", default="checkpoints/latest.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.weights is not None and len(args.weights) != len(args.data):
        ap.error("--weights must have exactly one weight per --data dir")
    trains, vals = [], []
    for i, d in enumerate(args.data):
        ds = Positions(d)
        if args.val_data:
            pool = len(ds)                             # fixed holdout: the whole dir trains
        else:
            pool = len(ds) - max(1, len(ds) // 20)     # tail 5% of EACH dataset = validation
            vals.append(Subset(ds, range(pool, len(ds))))
        w = 1.0 if args.weights is None else args.weights[i]
        target = int(round(w * pool))
        if target == pool:
            idx = range(pool)                          # unchanged lazy path (default behaviour)
        elif target < pool:
            idx = np.random.choice(pool, target, replace=False)
        else:
            idx = np.tile(np.arange(pool), -(-target // pool))[:target]   # oversample
        trains.append(Subset(ds, idx))
        print(f"{d}: {len(ds):,} positions")
        if args.weights is not None or args.val_data:
            print(f"    -> {target:,} train positions (weight {w})")
    kw = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    train = DataLoader(ConcatDataset(trains), batch_size=args.batch, shuffle=True, drop_last=True, **kw)
    if args.val_data:
        val = DataLoader(ConcatDataset([Positions(v) for v in args.val_data]),
                         batch_size=args.batch, **kw)
    else:
        val = DataLoader(ConcatDataset(vals), batch_size=args.batch, **kw)

    raw = build_model().to(device)
    if args.init:
        raw.load_state_dict(torch.load(args.init, map_location=device)["model"])
        print("initialised from", args.init)
    model = torch.compile(raw) if args.compile else raw
    print(f"{sum(p.numel() for p in raw.parameters()) / 1e6:.1f}M params on {device}")

    opt = torch.optim.AdamW(raw.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * len(train)
    if args.sched == "onecycle":
        # warm-up then cosine decay, stepped every batch
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, pct_start=0.05,
                                                    total_steps=total_steps)
    elif args.sched == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
    else:                                             # const: no decay
        sched = None
    writer = SummaryWriter()
    amp = dict(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda"))
    Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)
    best, step = float("inf"), 0

    for epoch in range(args.epochs):
        model.train()
        for x, y, v in train:
            x, y, v = x.to(device, non_blocking=True), y.to(device, non_blocking=True), v.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(**amp):
                logits, value = model(x)
                p_loss = F.cross_entropy(logits.float(), y)
                v_loss = F.mse_loss(value.float(), v)
                loss = p_loss + args.vw * v_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(raw.parameters(), 5.0)
            opt.step()
            if sched is not None:
                sched.step()
            if step % 100 == 0:
                writer.add_scalar("train/policy_loss", p_loss.item(), step)
                writer.add_scalar("train/value_loss", v_loss.item(), step)
                print(f"step {step}: policy={p_loss.item():.3f} value={v_loss.item():.3f}")
            step += 1

        model.eval()
        tot = correct = 0; pl = vl = 0.0
        with torch.inference_mode(), torch.autocast(**amp):
            for x, y, v in val:
                x, y, v = x.to(device), y.to(device), v.to(device)
                logits, value = model(x)
                pl += F.cross_entropy(logits.float(), y, reduction="sum").item()
                vl += F.mse_loss(value.float(), v, reduction="sum").item()
                correct += (logits.argmax(1) == y).sum().item(); tot += len(y)
        pl, vl, top1 = pl / tot, vl / tot, correct / tot
        print(f"epoch {epoch}: val_policy={pl:.3f} val_value_mse={vl:.3f} top1={top1:.2%}")
        writer.add_scalar("val/top1", top1, epoch)
        writer.add_scalar("val/policy_loss", pl, epoch)
        writer.add_scalar("val/value_mse", vl, epoch)
        torch.save({"model": raw.state_dict()}, args.ckpt)
        if pl + args.vw * vl < best:
            best = pl + args.vw * vl
            torch.save({"model": raw.state_dict()}, str(Path(args.ckpt).with_name("best.pt")))


if __name__ == "__main__":
    main()
