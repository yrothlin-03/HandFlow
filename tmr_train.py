# Source: TMR training, https://github.com/Mathux/TMR/blob/master/train.py with its configs
#   configs/train.yaml (batch 32), configs/trainer.yaml, configs/model/tmr.yaml + temos.yaml
#   (architecture, loss weights, lr 1e-4, temperature 0.1, thresholds 0.80 / 0.95),
#   configs/data/_base.yaml (distilbert-base-uncased tokens, all-mpnet-base-v2 sentences);
#   training / validation steps: https://github.com/leorebensabath/HandMDM/blob/main/TMR/src/model/tmr.py
#   ground-truth evaluation: as handmdm_eval.py (gt_m2t, gt_FID_halves), itself from HandMDM's eval.py.
#
# Adaptations:
#   - Plain PyTorch loop instead of Lightning + Hydra (the project uses neither). Same steps:
#     AdamW (lr 1e-4, other PyTorch defaults, as TEMOS.configure_optimizers), zero_grad /
#     backward / step on TMR.compute_loss, validation once per epoch, "last" checkpoint each epoch.
#   - Text features computed on the GPU at each batch with the same frozen models (DistilBERT
#     token embeddings, MPNet sentence embeddings) instead of precomputed files: same values,
#     and no tens of GB of token embeddings to store for the long HandX texts.
#   - Validation retrieval metrics (TMR: all_contrastive_metrics on the whole val set) on a fixed
#     random subset of val (--val-size): BOBSL3DT val has 131k keyids, too many for one
#     similarity matrix.
#   - 198D motions (HandX format), BOBSL3DT and HandX together (data/retrieval_dataset.py):
#     one normalization over the train frames of both, batches drawn from a single dataset
#     (negatives from the same domain), validation and test metrics per dataset. HandX val =
#     2,048 held-out train clips (no val split in HandX).
#   - Run directory in THMR's layout (config.json with "model" and "data", logs/checkpoints/
#     last.ckpt with motion_encoder.* / text_encoder.* keys): models.thmr.load_thmr reads it.
#     The motion mean / std used for normalization are saved in motion_stats.npz.
#   - Filtering of wrong negatives (TMR: MPNet text cosine, thresholds 0.80 in training, 0.95 in
#     the val metrics) per dataset: THMR's values for BOBSL3DT, none for HandX, whose templated
#     texts all pass both thresholds (see HandX198D). MPNet is then not run on HandX texts.
#     Training log: contrastive loss per dataset (0 would mean no negative left).
#   - --eval-test: R@k of the real test motions to their texts and FID between two halves of
#     them, computed like gt_m2t / gt_FID_halves in handmdm_eval.py (BOBSL3DT: comparable to THMR).
#
#   python tmr_train.py --epochs 10                       (common: BOBSL3DT + HandX)
#   python tmr_train.py --datasets bobsl3dt --run-dir checkpoints/tmr198d/bobsl   (one dataset)
#   python tmr_train.py --resume                          (continue after the last epoch)
#   python tmr_train.py --eval-test-only                  (test splits only)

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

from data.retrieval_dataset import (
    DEFAULT_HANDX,
    Bobsl198D,
    HandX198D,
    SingleSourceBatchSampler,
    collate_text_motion,
    combine_stats,
    read_keyids,
)
from data.bobsl3dt_loader import DEFAULT_ROOT
from data.convert_bobsl3dt import DEFAULT_OUT
from models.thmr import (
    TextToEmb,
    all_contrastive_metrics,
    all_contrastive_metrics_motion_to_text,
    build_tmr,
    calculate_activation_statistics,
    calculate_fid,
    get_sim_matrix,
    length_to_mask,
)
from models.thmr.tmr import collate_tensor_with_padding

DATASETS = {"bobsl3dt": Bobsl198D, "handx": HandX198D}

NFEATS = 198
RANKS = ["R01", "R02", "R03", "R05", "R10"]


def model_config(nfeats=NFEATS, text_nfeats=768):
    # configs/model/temos.yaml + tmr.yaml of TMR (= THMR's config.json, with nfeats 198)
    layers = {"latent_dim": 256, "ff_size": 1024, "num_layers": 6, "num_heads": 4, "dropout": 0.1, "activation": "gelu"}
    return {
        "_target_": "src.model.TMR",
        "motion_encoder": {"_target_": "src.model.ACTORStyleEncoder", "nfeats": nfeats, "vae": True, **layers},
        "text_encoder": {"_target_": "src.model.ACTORStyleEncoder", "nfeats": text_nfeats, "vae": True, **layers},
        "motion_decoder": {"_target_": "src.model.ACTORStyleDecoder", "nfeats": nfeats, **layers},
        "vae": True,
        "lmd": {"recons": 1.0, "latent": 1.0e-5, "kl": 1.0e-5, "contrastive": 0.1},
        "lr": 1e-4,
        "temperature": 0.1,
        "threshold_selfsim": 0.80,
        "threshold_selfsim_metrics": 0.95,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("checkpoints/tmr198d/common"))
    parser.add_argument("--datasets", nargs="+", choices=["bobsl3dt", "handx"], default=["bobsl3dt", "handx"])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_OUT, help="BOBSL3DT 198D (convert_bobsl3dt.py)")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="BOBSL3DT annotations")
    parser.add_argument("--handx-dir", type=Path, default=DEFAULT_HANDX, help="HandX LMDB (handx_preprocessor.py)")
    parser.add_argument("--handx-val-size", type=int, default=2048, help="HandX train clips held out as val")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-seconds", type=float, default=0.0)
    parser.add_argument("--max-seconds", type=float, default=3.0)
    parser.add_argument("--val-size", type=int, default=4096, help="BOBSL3DT val keyids used for validation")
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=0, help="steps per epoch (0 = whole epoch), for tests")
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=5, help="also keep epoch=XX.ckpt every N epochs")
    parser.add_argument("--token-model", default="distilbert-base-uncased")
    parser.add_argument("--sent-model", default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true", help="continue from <run-dir>/logs/checkpoints/last.ckpt")
    parser.add_argument("--eval-test", action="store_true", help="evaluate on the test splits at the end")
    parser.add_argument("--eval-test-only", action="store_true")
    parser.add_argument("--no-text-cache", action="store_true", help="encode BOBSL3DT texts at every batch")
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TextFeatures:
    """DistilBERT token embeddings (THMR text encoder input) + MPNet sentence embeddings
    (filtering of wrong negatives) for a list of texts. Texts given to precompute() are encoded
    once and kept on the GPU, like TMR's precomputed embeddings (BOBSL3DT: ~17k unique texts);
    the others (HandX: ~400k long texts) are encoded on the fly."""

    def __init__(self, token_model, sent_model, device):
        self.tokens = TextToEmb(token_model, device=device)
        self.sentences = TextToEmb(sent_model, mean_pooling=True, device=device)
        self.device = device
        self.cache = {}

    @torch.no_grad()
    def precompute(self, texts, batch_size=256):
        texts = [t for t in dict.fromkeys(texts) if t not in self.cache]
        for begin in range(0, len(texts), batch_size):
            chunk = texts[begin:begin + batch_size]
            out, sent = self.tokens(chunk), self.sentences(chunk)
            for i, text in enumerate(chunk):  # clone: do not keep the padded batch alive
                self.cache[text] = (out["x"][i, :out["length"][i]].clone(), sent[i].clone())

    def __call__(self, texts, sentences=True):
        if self.cache and all(t in self.cache for t in texts):
            tokens = [self.cache[t][0] for t in texts]
            length = [len(x) for x in tokens]
            text_x_dict = {"x": collate_tensor_with_padding(tokens), "length": length,
                           "mask": length_to_mask(length, device=self.device)}
            return text_x_dict, torch.stack([self.cache[t][1] for t in texts]) if sentences else None
        out = self.tokens(texts)
        length = out["length"].tolist()
        text_x_dict = {"x": out["x"], "length": length, "mask": length_to_mask(length, device=self.device)}
        return text_x_dict, self.sentences(texts) if sentences else None


def to_device(batch, model, text_features, device):
    """Batch on the device, with the filtering of wrong negatives of its dataset (batches come
    from a single dataset). sent_emb = None: no filtering (TMR's InfoNCE_with_filtering)."""
    source = DATASETS[batch["dataset"]]
    model.contrastive_loss_fn.threshold_selfsim = source.threshold_selfsim
    needs_sentences = source.threshold_selfsim is not None or source.threshold_selfsim_metrics is not None
    motion = batch["motion_x_dict"]
    text_x_dict, sent_emb = text_features(batch["text"], sentences=needs_sentences)
    return {
        "dataset": batch["dataset"],
        "motion_x_dict": {"x": motion["x"].to(device, non_blocking=True), "length": motion["length"],
                          "mask": motion["mask"].to(device, non_blocking=True)},
        "text_x_dict": text_x_dict,
        "sent_emb": sent_emb,
    }


def make_dataset(name, split, args, keyids=None):
    if name == "bobsl3dt":
        return Bobsl198D(split, root=args.root, data_dir=args.data_dir, min_seconds=args.min_seconds,
                         max_seconds=args.max_seconds, keyids=keyids)
    return HandX198D(split, root=args.handx_dir, val_size=args.handx_val_size, seed=args.seed)


def make_datasets(args):
    trains, vals = [], []
    for name in args.datasets:
        trains.append(make_dataset(name, "train", args))
        keyids = None
        if name == "bobsl3dt":  # fixed random subset of the 131k val keyids
            keyids = read_keyids(args.data_dir, "val")
            rng = np.random.default_rng(args.seed)
            keyids = sorted(rng.choice(keyids, size=min(args.val_size, len(keyids)), replace=False).tolist())
        vals.append(make_dataset(name, "val", args, keyids=keyids))
    stats = combine_stats([d.source_stats for d in trains])  # one normalization for all datasets
    for d in trains + vals:
        d.set_stats(stats)
    return trains, vals, stats


def train_epoch(model, loader, optimizer, text_features, args, epoch, global_step):
    model.train()
    sums, count, t0 = {}, 0, time.time()
    timing, t_prev = {"data": 0.0, "text": 0.0, "model": 0.0}, time.time()  # seconds, summed over steps
    contrastive = {name: [0.0, 0] for name in args.datasets}  # per dataset: sum, number of batches
    n_steps = min(len(loader), args.max_steps) if args.max_steps else len(loader)
    for step, batch in enumerate(loader):
        if step >= n_steps:
            break
        t_batch = time.time()
        batch = to_device(batch, model, text_features, args.device)
        t_text = time.time()
        losses = model.compute_loss(batch)
        optimizer.zero_grad(set_to_none=True)
        losses["loss"].backward()
        optimizer.step()
        global_step += 1

        for k, v in losses.items():
            sums[k] = sums.get(k, 0.0) + v.item()  # .item() waits for the GPU: step time is complete
        count += 1
        contrastive[batch["dataset"]][0] += losses["contrastive"].item()
        contrastive[batch["dataset"]][1] += 1
        timing["data"] += t_batch - t_prev
        timing["text"] += t_text - t_batch
        t_prev = time.time()
        timing["model"] += t_prev - t_text
        if (step + 1) % args.log_every == 0 or step + 1 == n_steps:
            speed = (step + 1) / (time.time() - t0)
            print(f"epoch {epoch} step {step + 1}/{n_steps} | "
                  + " ".join(f"{k} {sums[k] / count:.4f}" for k in sorted(sums))
                  + " | contrastive " + " ".join(f"{n} {c[0] / max(c[1], 1):.4f}" for n, c in contrastive.items())
                  + f" | {speed:.1f} it/s, epoch ETA {(n_steps - step - 1) / speed / 60:.0f} min | ms per step: "
                  + ", ".join(f"{k} {1000 * v / count:.0f}" for k, v in timing.items()), flush=True)
    out = {f"train_{k}": v / count for k, v in sums.items()}
    out.update({f"train_contrastive_{n}": c[0] / c[1] if c[1] else float("nan") for n, c in contrastive.items()})
    return out, global_step


@torch.no_grad()
def validate(model, loader, text_features, args):
    # TMR.validation_step + on_validation_epoch_end
    model.eval()
    sums, count, t_latents, m_latents, sent_embs = {}, 0, [], [], []
    for batch in loader:
        batch = to_device(batch, model, text_features, args.device)
        source = DATASETS[batch["dataset"]]
        losses, t_lat, m_lat = model.compute_loss(batch, return_all=True)
        for k, v in losses.items():
            sums[k] = sums.get(k, 0.0) + v.item()
        count += 1
        t_latents.append(t_lat)
        m_latents.append(m_lat)
        sent_embs.append(batch["sent_emb"])
    sim_matrix = get_sim_matrix(torch.cat(t_latents), torch.cat(m_latents)).cpu().numpy()
    threshold = source.threshold_selfsim_metrics  # None: only the exact text counts as correct
    emb = torch.cat(sent_embs).cpu().numpy() if threshold is not None else None
    metrics = all_contrastive_metrics(sim_matrix, emb=emb, threshold=threshold)
    out = {f"loss_{k}": v / count for k, v in sums.items()}
    out.update({k: v for k, v in metrics.items() if not k.endswith("/len")})
    return out


@torch.inference_mode()
def evaluate_gt(model, dataset, text_features, batch_size, device):
    """Real test motions -> their texts (gt_m2t) and FID between two halves (gt_FID_halves),
    as in handmdm_eval.py: first text of each keyid, mean latents, unique texts as candidates."""
    model.eval()
    samples = [dataset[i] for i in range(len(dataset))]
    texts = [s["text"] for s in samples]
    motion_latents = []
    for begin in range(0, len(samples), batch_size):
        batch = collate_text_motion(samples[begin:begin + batch_size])
        motion = batch["motion_x_dict"]
        x_dict = {"x": motion["x"].to(device), "length": motion["length"], "mask": motion["mask"].to(device)}
        motion_latents.append(model.encode(x_dict, modality="motion", sample_mean=True))
    unique_texts = np.unique(texts)
    text_latents = []
    for begin in range(0, len(unique_texts), batch_size):
        text_x_dict, _ = text_features([str(t) for t in unique_texts[begin:begin + batch_size]], sentences=False)
        text_latents.append(model.encode(text_x_dict, modality="text", sample_mean=True))
    gt, txt = torch.cat(motion_latents), torch.cat(text_latents)

    metrics = all_contrastive_metrics_motion_to_text(get_sim_matrix(gt, txt).cpu().numpy(), texts, unique_texts)
    indices = list(range(len(gt)))
    random.Random(0).shuffle(indices)
    half = len(indices) // 2
    metrics["FID_halves"] = float(round(calculate_fid(
        calculate_activation_statistics(gt[indices[:half]], normalize=True),
        calculate_activation_statistics(gt[indices[half:]], normalize=True)), 3))
    metrics["unique_texts/len"] = len(unique_texts)
    return metrics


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


def run_test(model, args, stats, text_features):
    results = {}
    for name in args.datasets:
        for split in DATASETS[name].eval_splits:
            dataset = make_dataset(name, split, args)
            dataset.set_stats(stats)
            metrics = evaluate_gt(model, dataset, text_features, args.batch_size, args.device)
            results[f"{name}/{split}"] = metrics
            print(f"{name} {split} ({len(dataset)} motions, {metrics['unique_texts/len']} texts): real motions -> texts "
                  + " ".join(f"{r} {metrics[f'm2t/{r}']}" for r in RANKS)
                  + f" | FID between halves {metrics['FID_halves']}", flush=True)
    (args.run_dir / "test_gt_metrics.json").write_text(json.dumps(results, indent=2))


def main():
    args = parse_args()
    seed_everything(args.seed)
    ckpt_dir = args.run_dir / "logs" / "checkpoints"
    last = ckpt_dir / "last.ckpt"
    text_features = TextFeatures(args.token_model, args.sent_model, args.device)

    model_cfg = model_config(text_nfeats=text_features.tokens.text_encoded_dim)
    model = build_tmr(model_cfg).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(f"TMR 198D: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, device {args.device}")

    if args.eval_test_only:
        state = torch.load(last, map_location=args.device, weights_only=False)
        model.load_state_dict(state["state_dict"])
        stats = dict(np.load(args.run_dir / "motion_stats.npz"))
        run_test(model, args, stats, text_features)
        return

    trains, vals, stats = make_datasets(args)
    bobsl_texts = [t for d in trains + vals if isinstance(d, Bobsl198D) for t in d.texts]
    if bobsl_texts and not args.no_text_cache:
        t0 = time.time()
        text_features.precompute(bobsl_texts)
        print(f"{len(text_features.cache)} BOBSL3DT texts encoded and kept on the GPU in {time.time() - t0:.0f} s", flush=True)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.run_dir / "motion_stats.npz", mean=stats["mean"], std=stats["std"])
    config = {
        "model": model_cfg,
        "data": {
            "datasets": args.datasets, "nfeats": NFEATS, "fps": 30, "motion_stats": "motion_stats.npz",
            "data_dir": str(args.data_dir), "handx_dir": str(args.handx_dir),
            "min_seconds": args.min_seconds, "max_seconds": args.max_seconds,
            "text_to_token_emb": {"modelname": args.token_model},
            "text_to_sent_emb": {"modelname": args.sent_model},
            "threshold_selfsim": {n: DATASETS[n].threshold_selfsim for n in args.datasets},
            "threshold_selfsim_metrics": {n: DATASETS[n].threshold_selfsim_metrics for n in args.datasets},
        },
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
                   "pin_memory": args.device == "cuda", "persistent_workers": args.num_workers > 0}
    sampler = SingleSourceBatchSampler([len(d) for d in trains], args.batch_size, seed=args.seed)
    sampler.epoch = start_epoch
    train_loader = DataLoader(ConcatDataset(trains), batch_sampler=sampler, **loader_args)
    val_loaders = {d.name: DataLoader(d, batch_size=args.batch_size, shuffle=False, **loader_args) for d in vals}
    print("batches per epoch: " + ", ".join(f"{d.name} {-(-len(d) // args.batch_size)}" for d in trains), flush=True)

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        row, global_step = train_epoch(model, train_loader, optimizer, text_features, args, epoch, global_step)
        for name, loader in val_loaders.items():
            metrics = validate(model, loader, text_features, args)
            row.update({f"val_{name}_{k}": v for k, v in metrics.items()})
            print(f"== epoch {epoch} val {name} | loss {metrics['loss_loss']:.4f} | t2m "
                  + " ".join(f"{r} {metrics[f't2m/{r}']}" for r in RANKS) + " | m2t "
                  + " ".join(f"{r} {metrics[f'm2t/{r}']}" for r in RANKS), flush=True)
        row = {"epoch": epoch, "step": global_step, "minutes": round((time.time() - t0) / 60, 1), **row}
        append_csv(args.run_dir / "logs" / "metrics.csv", row)
        save_checkpoint(last, model, optimizer, epoch, global_step)
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(ckpt_dir / f"epoch={epoch:02d}.ckpt", model, optimizer, epoch, global_step)
        print(f"== epoch {epoch} done in {row['minutes']} min, checkpoint saved", flush=True)

    if args.eval_test:
        run_test(model, args, stats, text_features)

if __name__ == "__main__":
    main()
