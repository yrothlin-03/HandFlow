# Source: https://github.com/leorebensabath/HandMDM/blob/main/eval.py (compute_features + metrics)
#
# Adaptations:
#   - Models are loaded with our ports (handmdm_inference.build_diffusion, models.thmr.load_thmr)
#     instead of Hydra/Lightning; data comes from data.bobsl3dt_loader.BOBSL3DT.
#   - Kept as in the original: test split, first text per sample, generated length = GT length
#     (or --fixed-length), guidance 15, GT and generated motions normalized with HandMDM's motion
#     statistics before THMR, THMR latents = VAE mean, DistilBERT token embeddings for the texts
#     (one text at a time), m2m / m2t R@k with tie averaging, FID on unit-norm latents,
#     generated motions cached in inference_<seed>.pickle and reused if the keyids match.
#   - Added to the saved metrics: m2t R@k of the ground-truth motions (upper bound of the
#     evaluator) and the FID between two halves of the ground truth (noise floor of FID).
#     The original computed both but only printed the first and discarded the second.
#   - --noise std: HandMDM's sampler adds noise of size posterior_variance where DDPM needs its square
#     root (docs/axis1.md §5.2 and §7). The default ("variance") is the paper's; "std" is the correct
#     size. Sampling only, no retraining. Results go to a separate folder (..._std).
#   - --split val (with --dataset bobsl3dt): a fixed random subset of --val-size clips of 0-3 s (the
#     durations HandMDM is trained on), to choose the guidance without looking at the test. Its
#     generated motions are not cached (disk space).
#   - --noise, --guidance and --seed accept several values, evaluated one after the other.
#   - Printed and saved: "speed", how much the generated motions move compared with the real ones,
#     which THMR's scores do not show, and "acceleration", the same on the changes of speed: well
#     above "speed", the motions tremble (motion_change).
#   - Not ported: smoothness / jerk scores (need the SMPL-X body model, not part of R@k/FID)
#     and the SMPL-X renderings. They will come with the visualization step.

import argparse
import functools
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from data.bobsl3dt_loader import BOBSL3DT, collate_tensor_with_padding, collate_text_motion, length_to_mask, read_split
from handmdm_inference import DEFAULT_RUN_DIR, build_diffusion, set_seed
from models.thmr import (
    TextToEmb,
    all_contrastive_metrics_motion_to_gt_motions,
    all_contrastive_metrics_motion_to_text,
    calculate_activation_statistics,
    calculate_fid,
    collate_x_dict,
    get_sim_matrix,
    load_thmr,
    save_metric,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_THMR_DIR = PROJECT_ROOT / "checkpoints" / "thmr" / "tmr_bobsl3dt"
RANKS = ["R01", "R02", "R03", "R05", "R10"]


def parse_args():
    parser = argparse.ArgumentParser(description="Reproduce HandMDM Table 2 (R@k, FID with THMR).")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--ckpt", default="last")
    parser.add_argument("--thmr-dir", type=Path, default=DEFAULT_THMR_DIR)
    parser.add_argument("--thmr-ckpt", default="last")
    parser.add_argument("--dataset", default="bobsl3dt_test_manually_cleaned_phon_ms")
    parser.add_argument("--split", default="test_unseen")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "datasets" / "HandMDM")
    parser.add_argument("--val-size", type=int, default=2048, help="number of clips, with --split val")
    parser.add_argument("--noise", nargs="+", choices=["variance", "std"], default=["variance"],
                        help="sampling noise (see header)")
    parser.add_argument("--guidance", type=float, nargs="+", default=[15.0])
    parser.add_argument("--seed", type=int, nargs="+", default=None, help="default: seed of the HandMDM run (1234)")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--fixed-length", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def chunks(n_items, batch_size):
    # same split as np.array_split(items, ceil(n / batch_size)) in the original
    nsplit = int(np.ceil(n_items / batch_size))
    return np.array_split(np.arange(n_items), nsplit)


def val_subset(dataset, size, seed, max_seconds=3.0):
    """Fixed random val clips, within the durations HandMDM is trained on. dataset: split "all";
    val.txt is missing from the release, val = all - train (as in data/convert_bobsl3dt.py)."""
    train = set(read_split(dataset.annotations_dir, "train"))
    first = {k: dataset.annotations[k]["annotations"][0] for k in dataset.keyids if k not in train}  # text used at test time
    keyids = [k for k, a in first.items() if a["end"] - a["start"] <= max_seconds]
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(keyids, size=min(size, len(keyids)), replace=False).tolist())


def motion_change(generated, real, order=1):
    """Mean frame-to-frame change of each feature, generated / real; median over the features.
    order 1 = speed (1 = moves as much as the real motions, near 0 = frozen), order 2 = acceleration."""
    gen, gt = (np.concatenate([np.abs(np.diff(np.asarray(x), n=order, axis=0)) for x in motions if len(x) > order]).mean(0)
               for motions in (generated, real))
    return round(float(np.median(gen[gt > 0] / gt[gt > 0])), 3)


@torch.inference_mode()
def compute_features(diffusion, thmr, text_model, dataset, guidance, batch_size,
                     inference_path=None, fixed_length=None):
    device = diffusion.device
    keyids = dataset.keyids

    # Reuse the generated motions of a previous run with the same samples
    cached = None
    if inference_path is not None and inference_path.is_file():
        with open(inference_path, "rb") as f:
            cached_motions, cached_keyids = pickle.load(f), pickle.load(f)
        if cached_keyids == keyids:
            print(f"Reusing generated motions from {inference_path}")
            cached = cached_motions

    all_data = [dataset.load_keyid(keyid) for keyid in keyids]
    texts = [elt["text"] for elt in all_data]

    gt_latents, gen_latents, generated_motions = [], [], []
    for idx in tqdm(chunks(len(all_data), batch_size), desc="Generate + encode motions"):
        data = [all_data[i] for i in idx]
        batch = collate_text_motion(data, device=device)
        lengths = batch["length"].to(device)
        if fixed_length is not None:
            lengths = torch.full_like(lengths, fixed_length)

        if cached is None:
            tx_uncond = data[0]["tx_uncond"]["x"].to(device)
            tx_emb_uncond = {
                "x": tx_uncond.expand(len(data), -1, -1),
                "length": torch.ones(len(data), dtype=torch.long, device=device),
            }
            infos = {"all_lengths": lengths, "all_texts": batch["text"], "guidance_weight": guidance}
            xstarts = diffusion(batch["tx"], tx_emb_uncond, infos, progress_bar=None)
        else:
            xstarts = collate_tensor_with_padding([torch.as_tensor(cached[i]).to(device) for i in idx])

        for i in range(len(xstarts)):
            generated_motions.append(xstarts[i, : lengths[i]].cpu().numpy())

        # THMR sees motions normalized with HandMDM's statistics
        gt_x = {"x": diffusion.motion_normalizer(batch["x"]), "length": batch["length"], "mask": batch["mask"]}
        gen_x = {"x": diffusion.motion_normalizer(xstarts), "length": lengths,
                 "mask": length_to_mask(lengths, device=device)}
        gt_latents.append(thmr.encode(gt_x, sample_mean=True))
        gen_latents.append(thmr.encode(gen_x, sample_mean=True))

    # Texts: DistilBERT token embeddings, one text at a time, then THMR text encoder
    unique_texts = np.unique(texts)
    unique_encoded = [text_model(str(text)) for text in tqdm(unique_texts, desc="Encode texts")]
    text_latents = []
    for idx in chunks(len(unique_encoded), batch_size):
        text_dict = collate_x_dict([unique_encoded[i] for i in idx], device=device)
        text_latents.append(thmr.encode(text_dict, sample_mean=True))

    if cached is None and inference_path is not None:
        with open(inference_path, "wb") as f:
            pickle.dump(generated_motions, f)
            pickle.dump(keyids, f)

    return {
        "keyids": keyids,
        "texts": texts,
        "unique_texts": unique_texts,
        "gt_latents": torch.cat(gt_latents),
        "gen_latents": torch.cat(gen_latents),
        "text_latents": torch.cat(text_latents),
        "speed": motion_change(generated_motions, [elt["x"] for elt in all_data]),
        "acceleration": motion_change(generated_motions, [elt["x"] for elt in all_data], order=2),
    }


def compute_metrics(result):
    gt, gen, txt = result["gt_latents"], result["gen_latents"], result["text_latents"]
    texts, unique_texts = result["texts"], result["unique_texts"]

    m2m_sims = get_sim_matrix(gen, gt).cpu().numpy()
    m2t_sims = get_sim_matrix(gen, txt).cpu().numpy()
    m2t_gt_sims = get_sim_matrix(gt, txt).cpu().numpy()

    metrics = all_contrastive_metrics_motion_to_gt_motions(m2m_sims, texts)
    metrics.update(all_contrastive_metrics_motion_to_text(m2t_sims, texts, unique_texts))
    metrics["FID"] = float(round(calculate_fid(
        calculate_activation_statistics(gt, normalize=True),
        calculate_activation_statistics(gen, normalize=True)), 3))
    metrics["unique_texts/len"] = len(unique_texts)

    # Evaluator references: ground-truth motions -> texts, and FID between two GT halves
    gt_text = all_contrastive_metrics_motion_to_text(m2t_gt_sims, texts, unique_texts)
    for key, val in gt_text.items():
        metrics[f"gt_{key}"] = val
    indices = list(range(len(gt)))
    random.Random(0).shuffle(indices)
    half = len(indices) // 2
    metrics["gt_FID_halves"] = float(round(calculate_fid(
        calculate_activation_statistics(gt[indices[:half]], normalize=True),
        calculate_activation_statistics(gt[indices[half:]], normalize=True)), 3))
    return metrics


def table_row(metrics):
    keys = [f"m2m/{r}" for r in RANKS] + [f"m2t/{r}" for r in RANKS] + ["FID"]
    return " & ".join(f"{metrics[k]:.2f}" for k in keys) + r" \\"


def main():
    args = parse_args()
    device = args.device

    # HandMDM
    ckpt = torch.load(args.run_dir / "checkpoints" / f"{args.ckpt}.ckpt", map_location="cpu", weights_only=False)
    diffusion = build_diffusion(args.run_dir, ckpt["state_dict"]).to(device)
    run_cfg = json.loads((args.run_dir / "config.json").read_text())
    epoch = ckpt.get("epoch")

    # THMR + its text model
    thmr, thmr_cfg, thmr_epoch = load_thmr(args.thmr_dir, args.thmr_ckpt, device=device)
    text_model = TextToEmb(thmr_cfg["data"]["text_to_token_emb"]["modelname"], device=device)
    text_model = functools.lru_cache(maxsize=None)(text_model)  # the texts are the same for every run

    seeds = args.seed if args.seed is not None else [run_cfg.get("seed", 1234)]
    is_val = args.split == "val"
    dataset = BOBSL3DT(args.dataset, "all" if is_val else args.split, root=args.data_root, device=device)
    if is_val:
        dataset.keyids = val_subset(dataset, args.val_size, run_cfg.get("seed", 1234))
    print(f"{len(dataset)} samples in {args.dataset}/{args.split} | noise {args.noise} | "
          f"guidance {args.guidance} | seed {seeds}", flush=True)

    noise_size = {"variance": diffusion.posterior_variance, "std": diffusion.posterior_variance.sqrt()}
    runs = {}
    for noise in args.noise:
        diffusion.posterior_variance = noise_size[noise]  # only used as the size of the sampling noise
        for guidance in args.guidance:
            suffix = "_std" if noise == "std" else ""
            out_dir = (args.run_dir / "metrics" / args.dataset / args.split
                       / f"guidance{guidance}_epoch{epoch}{suffix}")
            out_dir.mkdir(parents=True, exist_ok=True)
            for seed in seeds:
                set_seed(seed)
                result = compute_features(diffusion, thmr, text_model, dataset, guidance, args.batch_size,
                                          inference_path=None if is_val else out_dir / f"inference_{seed}.pickle",
                                          fixed_length=args.fixed_length)
                metrics = compute_metrics(result)
                metrics["speed"], metrics["acceleration"] = result["speed"], result["acceleration"]
                row = table_row(metrics)
                save_metric(out_dir / f"metrics_thmr_epoch{thmr_epoch}_seed{seed}.yaml", metrics, metric_str=row)
                if not runs:
                    print(f"GT motions -> texts: {[metrics[f'gt_m2t/{r}'] for r in RANKS]} | "
                          f"GT halves FID: {metrics['gt_FID_halves']}")
                    print("noise guidance seed | m2m R@1,2,3,5,10 & m2t R@1,2,3,5,10 & FID | speed acceleration (1 = real)")
                print(f"{noise:>8} {guidance:>5} {seed} | {row} | {metrics['speed']:.2f} {metrics['acceleration']:.2f}", flush=True)
                runs.setdefault((noise, guidance), []).append(metrics)

    if len(seeds) > 1:
        print("mean ± std over the seeds")
        for (noise, guidance), values in runs.items():
            print(f"{noise:>8} {guidance:>5} | " + " ".join(
                f"{k} {np.mean([v[k] for v in values]):.2f}±{np.std([v[k] for v in values]):.2f}"
                for k in ["m2m/R01", "m2m/R03", "m2m/R10", "m2t/R01", "m2t/R03", "m2t/R10", "FID"]))
    print(f"Saved in {args.run_dir / 'metrics' / args.dataset / args.split}")


if __name__ == "__main__":
    main()
