# Train HandMDM on our 198D motions: experiments (c1) BOBSL3DT, (c2) HandX, (c3) both,
# (c4) a subset of BOBSL3DT (docs/axis1.md §7).
# Source: HandMDM training, https://github.com/leorebensabath/HandMDM/blob/main/train.py with
#   configs/train_bobsl.yaml (batch 128, val split), configs/mdm.yaml (denoiser 8 layers x 512,
#   cosine schedule s = 0.008, T = 100, x prediction, lr 1e-4, extracts of 0-3 s),
#   configs/experiment/_base_bobsl.yaml (drop_cond 0.05), configs/trainer.yaml (300 epochs,
#   checkpoint every 25 epochs + last), configs/defaults.yaml (seed 1234);
#   training_step / validation_step / configure_optimizers (AdamW) of
#   https://github.com/leorebensabath/HandMDM/blob/main/src/model/gaussian.py
#   (the loss itself is GaussianDiffusion.diffusion_step of our port, models/handmdm/diffusion.py).
#
# Adaptations:
#   - Plain PyTorch loop instead of Lightning + Hydra (as tmr_train.py). Same steps: AdamW (lr 1e-4,
#     other PyTorch defaults), zero_grad / backward / step on diffusion_step, validation loss once
#     per epoch, last checkpoint each epoch, epoch=XX.ckpt every --save-every epochs.
#   - 198D motions (BOBSL3DT and / or HandX, data/generation_dataset.py) instead of 274D; HandX
#     texts as 3 CLIP tokens. Only nfeats changes in the model (274 -> 198).
#   - Batches drawn from a single dataset (SingleSourceBatchSampler): in (c3) the BOBSL3DT batches
#     are padded as in (c1), not to the 60 frames of HandX (the loss also averages over padding),
#     so (c3) differs from (c1) only by the added HandX batches.
#   - Motion and text statistics computed at the start from the training data (HandMDM: files
#     written once by prepare/motion_stats.py and text_stats.py); with two datasets, mean / std of
#     their union. They are stored in the model buffers, hence in the checkpoints, as in HandMDM.
#   - Validation: a fixed random subset of BOBSL3DT val (--val-size, as tmr_train.py), the held-out
#     HandX val clips, one loss per dataset, computed with a fixed noise seed so that epochs are
#     comparable (HandMDM: new noise at each validation).
#   - --bobsl-train-size: random subset of the BOBSL3DT train keyids, for (c4).
#   - Run directory readable by handmdm_inference.py and handmdm_eval.py: config.json with the
#     "diffusion" section of HandMDM, checkpoints/last.ckpt with "state_dict".
#
#   python handmdm_train.py --datasets bobsl3dt --run-dir checkpoints/handmdm198d/c1
#   python handmdm_train.py --datasets handx --run-dir checkpoints/handmdm198d/c2
#   python handmdm_train.py --run-dir checkpoints/handmdm198d/c3     (BOBSL3DT + HandX)
#   python handmdm_train.py ... --resume                             (after the last epoch)

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from data.bobsl3dt_loader import DEFAULT_ROOT, collate_text_motion
from data.convert_bobsl3dt import DEFAULT_OUT
from data.generation_dataset import DEFAULT_HANDX_CLIP, Bobsl198DGen, HandX198DGen
from data.retrieval_dataset import DEFAULT_HANDX, SingleSourceBatchSampler, combine_stats, read_keyids
from models.handmdm import CosineBetaSchedule, GaussianDiffusion, Normalizer, TransformerDenoiser

NFEATS = 198
FPS = 30  # BOBSL3DT resampled from 25 fps by the conversion, HandX native


def model_config(nfeats=NFEATS, tx_dim=512):
    """HandMDM's configs/mdm.yaml, "diffusion" section (_target_ kept for traceability)."""
    return {
        "_target_": "src.model.gaussian.GaussianDiffusion",
        "denoiser": {"_target_": "src.model.mdm_smpl.TransformerDenoiser", "nfeats": nfeats, "tx_dim": tx_dim,
                     "latent_dim": 512, "ff_size": 2048, "num_layers": 8, "num_heads": 8, "dropout": 0.1,
                     "activation": "gelu", "nb_registers": 2},
        "schedule": {"_target_": "src.model.schedule.cosine.CosineBetaSchedule", "s": 0.008},
        "timesteps": 100,
        "prediction": "x",
        "lr": 1e-4,
    }


def build_diffusion(cfg, motion_stats, text_stats):
    denoiser = TransformerDenoiser(**{k: v for k, v in cfg["denoiser"].items() if k != "_target_"})
    return GaussianDiffusion(
        denoiser=denoiser,
        schedule=CosineBetaSchedule(s=cfg["schedule"]["s"]),
        timesteps=cfg["timesteps"],
        motion_normalizer=Normalizer(mean=motion_stats["mean"], std=motion_stats["std"], eps=1e-12),
        text_normalizer=Normalizer(mean=text_stats["mean"], std=text_stats["std"], eps=1e-12),
        prediction=cfg["prediction"],
    )


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_datasets(args):
    trains, vals = [], []
    rng = np.random.default_rng(args.seed)
    for name in args.datasets:
        if name == "bobsl3dt":
            common = {"root": args.root, "data_dir": args.data_dir, "min_seconds": args.min_seconds,
                      "max_seconds": args.max_seconds, "drop_cond": args.drop_cond}
            keyids = None
            if args.bobsl_train_size:  # (c4)
                keyids = read_keyids(args.data_dir, "train")
                keyids = sorted(rng.choice(keyids, size=min(args.bobsl_train_size, len(keyids)), replace=False).tolist())
            trains.append(Bobsl198DGen("train", keyids=keyids, **common))
            val = read_keyids(args.data_dir, "val")  # same subset as tmr_train.py with the same seed
            val = sorted(np.random.default_rng(args.seed).choice(val, size=min(args.val_size, len(val)), replace=False).tolist())
            vals.append(Bobsl198DGen("val", keyids=val, **common))
        else:
            common = {"root": args.handx_dir, "clip_dir": args.handx_clip_dir, "val_size": args.handx_val_size,
                      "seed": args.seed, "drop_cond": args.drop_cond}
            trains.append(HandX198DGen("train", **common))
            vals.append(HandX198DGen("val", **common))
    motion_stats = combine_stats([d.source_stats for d in trains])
    text_stats = combine_stats([d.text_stats() for d in trains])
    return trains, vals, motion_stats, text_stats


def to_device(batch, device):
    tx = batch["tx"]
    return {
        "x": batch["x"].to(device, non_blocking=True),
        "mask": batch["mask"].to(device, non_blocking=True),
        "length": batch["length"].to(device, non_blocking=True),
        "tx": {"x": tx["x"].to(device, non_blocking=True), "length": tx["length"].to(device),
               "mask": tx["mask"].to(device)},
    }


def train_epoch(model, loader, optimizer, args, epoch, global_step):
    model.train()
    t0 = t_prev = time.time()
    losses = {name: [0.0, 0] for name in args.datasets}  # per dataset: sum, number of batches
    timing = {"data": 0.0, "model": 0.0}
    n_steps = min(len(loader), args.max_steps) if args.max_steps else len(loader)
    for step, batch in enumerate(loader):
        if step >= n_steps:
            break
        t_batch = time.time()
        name = batch["dataset"][0]
        loss = model.diffusion_step(to_device(batch, args.device), step, training=True)["loss"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        global_step += 1

        losses[name][0] += loss.item()  # .item() waits for the GPU: the step time is complete
        losses[name][1] += 1
        timing["data"] += t_batch - t_prev
        t_prev = time.time()
        timing["model"] += t_prev - t_batch
        if (step + 1) % args.log_every == 0 or step + 1 == n_steps:
            speed = (step + 1) / (time.time() - t0)
            print(f"epoch {epoch} step {step + 1}/{n_steps} | loss "
                  + " ".join(f"{n} {s / max(c, 1):.4f}" for n, (s, c) in losses.items())
                  + f" | {speed:.1f} it/s, epoch ETA {(n_steps - step - 1) / speed / 60:.0f} min | ms per step: "
                  + ", ".join(f"{k} {1000 * v / (step + 1):.0f}" for k, v in timing.items()), flush=True)
    total = sum(s for s, _ in losses.values()) / max(sum(c for _, c in losses.values()), 1)
    row = {"train_loss": total}
    row.update({f"train_loss_{n}": s / c if c else float("nan") for n, (s, c) in losses.items()})
    return row, global_step


@torch.no_grad()
def validate(model, loader, args):
    # validation_step of HandMDM (same loss, no gradient), with a fixed noise seed
    model.eval()
    devices = [torch.device(args.device).index or 0] if str(args.device).startswith("cuda") else []
    total, count = 0.0, 0
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(args.seed)
        for step, batch in enumerate(loader):
            total += model.diffusion_step(to_device(batch, args.device), step)["loss"].item() * len(batch["x"])
            count += len(batch["x"])
    return total / count


def save_checkpoint(path, model, optimizer, epoch, global_step):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "global_step": global_step}, tmp)
    os.replace(tmp, path)  # never a half-written last.ckpt if the job is killed


def append_csv(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("checkpoints/handmdm198d/c3"))
    parser.add_argument("--datasets", nargs="+", choices=["bobsl3dt", "handx"], default=["bobsl3dt", "handx"])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="BOBSL3DT annotations (and CLIP embeddings)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_OUT, help="BOBSL3DT 198D LMDB and splits")
    parser.add_argument("--handx-dir", type=Path, default=DEFAULT_HANDX)
    parser.add_argument("--handx-clip-dir", type=Path, default=DEFAULT_HANDX_CLIP)
    parser.add_argument("--handx-val-size", type=int, default=2048)
    parser.add_argument("--val-size", type=int, default=4096, help="BOBSL3DT val keyids used for the val loss")
    parser.add_argument("--bobsl-train-size", type=int, default=0, help="(c4): random subset of the train keyids, 0 = all")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--drop-cond", type=float, default=0.05)
    parser.add_argument("--min-seconds", type=float, default=0.0)
    parser.add_argument("--max-seconds", type=float, default=3.0)
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=0, help="stop each epoch after this many steps (speed tests)")
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    last = args.run_dir / "checkpoints" / "last.ckpt"

    trains, vals, motion_stats, text_stats = make_datasets(args)
    cfg = model_config()
    model = build_diffusion(cfg, motion_stats, text_stats).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f"HandMDM 198D: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, device {args.device}")

    args.run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "diffusion": cfg,
        "data": {"datasets": args.datasets, "nfeats": NFEATS, "fps": FPS, "text_encoder": "ViT-B/32",
                 "text_tokens": {"bobsl3dt": "sentence (1 token)", "handx": "left, right, interaction (3 tokens)"},
                 "min_seconds": args.min_seconds, "max_seconds": args.max_seconds, "drop_cond": args.drop_cond},
        "train": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (args.run_dir / "config.json").write_text(json.dumps(config, indent=2))

    start_epoch, global_step = 0, 0
    if args.resume and last.exists():
        state = torch.load(last, map_location=args.device, weights_only=False)
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, global_step = state["epoch"] + 1, state["global_step"]
        print(f"Resumed from {last} (epoch {state['epoch']})", flush=True)

    loader_args = {"num_workers": args.num_workers, "collate_fn": collate_text_motion,
                   "pin_memory": str(args.device).startswith("cuda"), "persistent_workers": args.num_workers > 0}
    sampler = SingleSourceBatchSampler([len(d) for d in trains], args.batch_size, seed=args.seed)
    sampler.epoch = start_epoch
    train_loader = DataLoader(ConcatDataset(trains), batch_sampler=sampler, **loader_args)
    val_loaders = {d.name: DataLoader(d, batch_size=args.batch_size, shuffle=False, **loader_args) for d in vals}
    print("batches per epoch: " + ", ".join(f"{d.name} {-(-len(d) // args.batch_size)}" for d in trains), flush=True)

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        row, global_step = train_epoch(model, train_loader, optimizer, args, epoch, global_step)
        for name, loader in val_loaders.items():
            row[f"val_loss_{name}"] = validate(model, loader, args)
        row = {"epoch": epoch, "step": global_step, "minutes": round((time.time() - t0) / 60, 1), **row}
        append_csv(args.run_dir / "logs" / "metrics.csv", row)
        save_checkpoint(last, model, optimizer, epoch, global_step)
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(last.with_name(f"epoch={epoch:03d}.ckpt"), model, optimizer, epoch, global_step)
        print(f"== epoch {epoch} done in {row['minutes']} min | "
              + " ".join(f"{k} {v:.4f}" for k, v in row.items() if "loss" in k) + " | checkpoint saved", flush=True)


if __name__ == "__main__":
    main()
