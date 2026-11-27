import argparse
from pathlib import Path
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
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--vw", type=float, default=1.0, help="weight of the value loss")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--init", default=None, help="checkpoint to start from (fine-tuning)")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--ckpt", default="checkpoints/latest.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    trains, vals = [], []
    for d in args.data:                                # tail 5% of EACH dataset = validation
        ds = Positions(d)
        n_val = max(1, len(ds) // 20)
        trains.append(Subset(ds, range(len(ds) - n_val)))
        vals.append(Subset(ds, range(len(ds) - n_val, len(ds))))
        print(f"{d}: {len(ds):,} positions")
    kw = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    train = DataLoader(ConcatDataset(trains), batch_size=args.batch, shuffle=True, drop_last=True, **kw)
    val = DataLoader(ConcatDataset(vals), batch_size=args.batch, **kw)

    raw = build_model().to(device)
    if args.init:
        raw.load_state_dict(torch.load(args.init, map_location=device)["model"])
        print("initialised from", args.init)
    model = torch.compile(raw) if args.compile else raw
    print(f"{sum(p.numel() for p in raw.parameters()) / 1e6:.1f}M params on {device}")

    opt = torch.optim.AdamW(raw.parameters(), lr=args.lr, weight_decay=1e-4)
    # warm-up then cosine decay, stepped every batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, pct_start=0.05,
                                                total_steps=args.epochs * len(train))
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
            opt.step(); sched.step()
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
