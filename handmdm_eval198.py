# Evaluate HandMDM models with our 198D judges (tmr_train.py): ours (c1-c4, handmdm_train.py), or the
#   official one (274D) on HandX, which it never saw (zero-shot, docs/axis1.md §7, b).
# Source: https://github.com/leorebensabath/HandMDM/blob/main/eval.py (compute_features), already
#   ported for the official 274D model in handmdm_eval.py, which stays untouched (Table 2).
#
# Reused as is from handmdm_eval.py: chunks, compute_metrics (m2m / m2t R@k with tie averaging, FID
#   on unit-norm latents, gt_m2t and gt_FID_halves as references), table_row.
# Kept from eval.py: one motion per test sample, from its first text, with the length of the real
#   motion; guidance 15; judge latents = VAE mean; candidates = all the real motions (m2m) or all the
#   unique texts (m2t) of the split.
# Adaptations:
#   - Data: our 198D datasets instead of the 274D BOBSL3DT loader. Each sample is read twice, from
#     the generator's dataset (raw motion, CLIP tokens) and from the judge's one (normalized motion,
#     text read by the judge): for HandX these two texts differ (3 fields / merged text of the same
#     paraphrase).
#   - Judge input normalized with the judge's own statistics (motion_stats.npz), not the
#     generator's: c1, c2 and c3 have different statistics, the judge must see the same input.
#   - Null text "" padded to the number of tokens the model saw in training (HandX: 3). In training a
#     dropped text is padded like the rest of its batch, and the padding shifts the positions of the
#     motion frames. eval.py passes the single token, which is right for its one-token texts only.
#   - A judge is refused on a dataset it was not trained on (docs/axis1.md §6.3).
#   - Several guidance weights and seeds per run (real motions and texts are encoded once), the seed
#     being reset before each generation. HandMDM's guidance (15) was chosen for BOBSL3DT: for HandX,
#     compare values on --split val, never on test.
#   - --noise std: HandMDM's sampler adds noise of size posterior_variance where DDPM needs its square
#     root (models/handmdm/diffusion.py keeps the original behaviour). With too little noise the
#     samples shrink towards the average motion: hands almost still at guidance 1. The default
#     ("variance") is HandMDM's; "std" is the correct size. Sampling only, no retraining.
#   - Printed next to the scores: speeds and start distance of the generated motions over those of the
#     real ones (data/motion_stats.py, on a fixed subset), which the judge does not measure.
#   - --ckpt accepts several checkpoints of the run, evaluated one after the other on the same samples,
#     with the same seeds (to choose the number of epochs).
#   - Models trained on BOBSL3DT only (official, c1) know texts of one token: on HandX they get the
#     merged text as one token, cut by CLIP at 77 tokens (docs/axis1.md §4).
#   - Official model: it generates 274D motions at 25 fps, as in handmdm_eval.py, with the number of
#     frames that covers the real clip (HandX, 60 frames at 30 fps: 51), converted to 198D at 30 fps
#     (data/bobsl_to_handx.py, on CPU) and cut to the real length. The judge, the real motions and the
#     metrics are then exactly those of c2.
#   - ranks_seed<S>.npz: rank of the right text for every sample, generated and real motion, to
#     analyse the failures by type of text.
#   - Generated motions are not cached (HandX test: 460 MB per run); --save-motions keeps a fixed
#     random subset for the visualizations (handmdm_visualize198.py), with the real motions and
#     the rank the judge gives to the right text (1 = first), to pick successes and failures.
#
#   python handmdm_eval198.py --run-dir checkpoints/handmdm198d/c2 --dataset handx --split val \
#       --judge-dir checkpoints/tmr198d/handx --judge-ckpt epoch=74 --guidance 1 2.5 5 10 15
#   Zero-shot: the same with --run-dir checkpoints/handmdm/mdm_bobsl3dt_phonology_hms

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from data.bobsl_to_handx import DST_FPS, SRC_FPS, BobslToHandX
from data.bobsl3dt_loader import NFEATS as OFFICIAL_NFEATS
from data.bobsl3dt_loader import DEFAULT_ROOT, collate_tensor_with_padding, collate_text_motion, length_to_mask
from data.convert_bobsl3dt import DEFAULT_OUT
from data.generation_dataset import DEFAULT_HANDX_CLIP, Bobsl198DGen, HandX198DGen
from data.motion_stats import FINGER_SPEED, START_DISTANCE, WRIST_SPEED, all_stats, share_apart
from data.retrieval_dataset import DEFAULT_HANDX, EPS, Bobsl198D, HandX198D, read_keyids
from handmdm_eval import RANKS, chunks, compute_metrics, table_row
from handmdm_inference import build_diffusion, set_seed
from models.thmr import TextToEmb, collate_x_dict, get_sim_matrix, load_thmr, save_metric

N_STATS = 200  # motions used for the motion measures
TEXT_TOKENS = {"bobsl3dt": 1, "handx": 3}  # CLIP tokens per text (data/generation_dataset.py)


def parse_args():
    parser = argparse.ArgumentParser(description="R@k and FID of a 198D HandMDM model with a 198D judge.")
    parser.add_argument("--run-dir", type=Path, required=True, help="generator, e.g. checkpoints/handmdm198d/c2")
    parser.add_argument("--ckpt", nargs="+", default=["last"], help="one or more names in <run-dir>/checkpoints")
    parser.add_argument("--judge-dir", type=Path, required=True, help="e.g. checkpoints/tmr198d/handx")
    parser.add_argument("--judge-ckpt", default="last")
    parser.add_argument("--dataset", choices=list(TEXT_TOKENS), required=True)
    parser.add_argument("--split", required=True, help="handx: val, test | bobsl3dt: val, test_seen, test_unseen")
    parser.add_argument("--guidance", type=float, nargs="+", default=[15.0])
    parser.add_argument("--noise", choices=["variance", "std"], default="variance", help="sampling noise (see header)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1234])
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--save-motions", type=int, default=200, help="motions saved per run, 0 = none")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="BOBSL3DT annotations (and CLIP embeddings)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_OUT, help="BOBSL3DT 198D LMDB and splits")
    parser.add_argument("--handx-dir", type=Path, default=DEFAULT_HANDX)
    parser.add_argument("--handx-clip-dir", type=Path, default=DEFAULT_HANDX_CLIP)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def is_official(run_cfg):
    return run_cfg["diffusion"]["denoiser"]["nfeats"] == OFFICIAL_NFEATS


def check_setup(args, run_cfg, judge_cfg):
    """Refuse the comparisons that would give wrong scores; return the number of text tokens, and
    whether the HandX text must be merged into one token."""
    trained_on = ["bobsl3dt"] if is_official(run_cfg) else run_cfg["data"]["datasets"]
    judge_datasets = judge_cfg["data"]["datasets"]
    if args.dataset not in judge_datasets:
        raise SystemExit(f"Judge trained on {judge_datasets}: it cannot evaluate {args.dataset} (docs/axis1.md §6.3)")
    if args.split == "val" and not is_official(run_cfg):  # the held-out val samples depend on these values
        for key in ("seed", "val_size", "handx_val_size"):
            ours, judge = run_cfg["train"][key], judge_cfg["train"][key]
            if ours != judge:
                raise SystemExit(f"{key} differs between generator ({ours}) and judge ({judge}): different val sets")
    if TEXT_TOKENS[args.dataset] > max(TEXT_TOKENS[d] for d in trained_on):
        return 1, True  # the 3 HandX tokens are unknown to a model trained on BOBSL3DT only
    # At least the smallest number of tokens seen in training (3 for a model trained on HandX only)
    return max(TEXT_TOKENS[args.dataset], min(TEXT_TOKENS[d] for d in trained_on)), False


def make_datasets(args, train_cfg, judge_stats, merged=False):
    """The same samples for the generator (raw motion, CLIP tokens) and for the judge."""
    if args.dataset == "handx":
        common = {"root": args.handx_dir, "val_size": train_cfg["handx_val_size"], "seed": train_cfg["seed"]}
        gen_data = HandX198DGen(args.split, clip_dir=args.handx_clip_dir, merged=merged, **common)
        judge_data = HandX198D(args.split, stats=judge_stats, **common)
    else:
        keyids = None
        if args.split == "val":  # same subset as tmr_train.py and handmdm_train.py
            keyids = read_keyids(args.data_dir, "val")
            rng = np.random.default_rng(train_cfg["seed"])
            keyids = sorted(rng.choice(keyids, size=min(train_cfg["val_size"], len(keyids)), replace=False).tolist())
        common = {"root": args.root, "data_dir": args.data_dir, "keyids": keyids}
        gen_data = Bobsl198DGen(args.split, **common)
        judge_data = Bobsl198D(args.split, stats=judge_stats, **common)
    gen_data.is_training = judge_data.is_training = False  # first text, never dropped
    return gen_data, judge_data


def pad_tokens(x, length, n_tokens):
    """Text tokens [B, n, 512] padded to at least n_tokens, with their mask, as HandMDM's collate."""
    if x.shape[1] < n_tokens:
        x = torch.cat([x, x.new_zeros(x.shape[0], n_tokens - x.shape[1], x.shape[2])], dim=1)
    mask = torch.arange(x.shape[1], device=x.device)[None] < length[:, None]
    return {"x": x, "length": length, "mask": mask}


def source_length(n):
    """Frames at 25 fps that cover n frames at 30 fps (the inverse of resample_hand)."""
    return -(-(n - 1) * SRC_FPS // DST_FPS) + 1


def to_198(converter, motions, lengths, batch_size=32):
    """Official 274D motions (25 fps) -> 198D (30 fps), cut to the given lengths."""
    out = []
    for idx in chunks(len(motions), batch_size):
        out += [torch.from_numpy(o["x"]) for o in converter.convert_batch([motions[i].numpy() for i in idx])]
    assert all(len(x) >= n for x, n in zip(out, lengths))
    return [x[:n] for x, n in zip(out, lengths)]


@torch.inference_mode()
def generate(diffusion, gen_data, guidance, n_tokens, batch_size, converter=None):
    """One 198D motion per sample, with the length of the real one (compute_features of eval.py).
    converter: for the official model only."""
    device, motions = diffusion.device, []
    for idx in chunks(len(gen_data), batch_size):
        batch = collate_text_motion([gen_data[int(i)] for i in idx], device=device)
        lengths = batch["length"].to(device)
        if converter is not None:
            lengths = torch.tensor([source_length(n) for n in lengths.tolist()], device=device)
        tx_emb = pad_tokens(batch["tx"]["x"], batch["tx"]["length"], n_tokens)
        uncond = batch["tx_uncond"]["x"].to(device).expand(len(idx), -1, -1)
        ones = torch.ones(len(idx), dtype=torch.long, device=device)
        tx_emb_uncond = pad_tokens(uncond, ones, tx_emb["x"].shape[1])
        infos = {"all_lengths": lengths, "all_texts": batch["text"], "guidance_weight": guidance}
        xstarts = diffusion(tx_emb, tx_emb_uncond, infos, progress_bar=None).cpu()
        generated = [x[:n] for x, n in zip(xstarts, lengths.tolist())]
        motions += generated if converter is None else to_198(converter, generated, batch["length"].tolist())
    return motions


@torch.inference_mode()
def encode_motions(judge, motions, batch_size, device):
    """Judge latents of motions already normalized with the judge's statistics."""
    latents = []
    for idx in chunks(len(motions), batch_size):
        x_dict = collate_x_dict([{"x": motions[i], "length": len(motions[i])} for i in idx], device=device)
        latents.append(judge.encode(x_dict, modality="motion", sample_mean=True))
    return torch.cat(latents)


@torch.inference_mode()
def encode_texts(judge, text_model, texts, batch_size, device):
    latents = []
    for idx in chunks(len(texts), batch_size):
        out = text_model([str(texts[i]) for i in idx])
        x_dict = {"x": out["x"], "length": out["length"].tolist(), "mask": length_to_mask(out["length"], device=device)}
        latents.append(judge.encode(x_dict, modality="text", sample_mean=True))
    return torch.cat(latents)


def subset(n_total, n):
    """A fixed random subset, the same for every model."""
    return np.sort(np.random.default_rng(0).permutation(n_total)[:n])


def text_ranks(result):
    """Rank of the right text among the unique texts for each generated motion (1 = first)."""
    sims = get_sim_matrix(result["gen_latents"], result["text_latents"]).cpu().numpy()
    right = np.searchsorted(result["unique_texts"], result["texts"])  # unique_texts is sorted
    return 1 + (sims > sims[np.arange(len(sims)), right][:, None]).sum(1)


def save_motions(path, n, gen_data, motions, texts, keyids, ranks):
    """A fixed random subset, generated and real, in raw 198D."""
    idx = subset(len(motions), n)
    np.savez(path, generated=collate_tensor_with_padding([motions[i] for i in idx]).numpy(),
             real=collate_tensor_with_padding([gen_data[int(i)]["x"] for i in idx]).numpy(),
             length=np.array([len(motions[i]) for i in idx]), rank_m2t=ranks[idx],
             texts=np.array([texts[i] for i in idx]), keyids=np.array([keyids[i] for i in idx]))


def main():
    args = parse_args()
    device = args.device

    # Generator checkpoints: a missing one is reported now, not after the first evaluations
    ckpt_paths = [args.run_dir / "checkpoints" / f"{name}.ckpt" for name in args.ckpt]
    missing = [str(path) for path in ckpt_paths if not path.is_file()]
    if missing:
        raise SystemExit(f"Checkpoint not found: {', '.join(missing)}")
    run_cfg = json.loads((args.run_dir / "config.json").read_text())

    # Judge, its text model and its statistics
    judge, judge_cfg, judge_epoch = load_thmr(args.judge_dir, args.judge_ckpt, device=device)
    n_tokens, merged = check_setup(args, run_cfg, judge_cfg)
    converter = BobslToHandX() if is_official(run_cfg) else None
    text_model = TextToEmb(judge_cfg["data"]["text_to_token_emb"]["modelname"], device=device)
    judge_stats = dict(np.load(args.judge_dir / "motion_stats.npz"))
    mean, std = torch.as_tensor(judge_stats["mean"]), torch.as_tensor(judge_stats["std"])

    train_cfg = judge_cfg["train"] if is_official(run_cfg) else run_cfg["train"]  # only for the val samples
    gen_data, judge_data = make_datasets(args, train_cfg, judge_stats, merged)
    samples = [judge_data[i] for i in range(len(judge_data))]
    texts, keyids = [s["text"] for s in samples], [s["keyid"] for s in samples]
    assert keyids == [str(k) for k in (gen_data.keys if args.dataset == "handx" else gen_data.keyids)]
    unique_texts = np.unique(texts)
    print(f"generator {args.run_dir} {' '.join(args.ckpt)} | judge {args.judge_dir} epoch {judge_epoch} | "
          f"{args.dataset} {args.split}: {len(samples)} motions, {len(unique_texts)} texts, {n_tokens} text token(s)"
          + (", merged HandX text" if merged else "") + (", 274D converted to 198D" if converter else ""), flush=True)

    # References, encoded once
    result = {
        "texts": texts,
        "unique_texts": unique_texts,
        "gt_latents": encode_motions(judge, [s["motion_x_dict"]["x"] for s in samples], args.batch_size, device),
        "text_latents": encode_texts(judge, text_model, unique_texts, args.batch_size, device),
    }
    del samples
    real_ranks = text_ranks({**result, "gen_latents": result["gt_latents"]})
    stats_idx = subset(len(texts), N_STATS)
    real_stats = all_stats([gen_data[int(i)]["x"] for i in stats_idx])

    runs = []
    for ckpt_path in ckpt_paths:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        diffusion = build_diffusion(args.run_dir, ckpt["state_dict"]).to(device)
        epoch = ckpt["epoch"]
        del ckpt
        if args.noise == "std":  # only used as the size of the sampling noise
            diffusion.posterior_variance = diffusion.posterior_variance.sqrt()

        for guidance in args.guidance:
            out_dir = args.run_dir / "metrics" / args.dataset / args.split / f"guidance{guidance}_epoch{epoch}{'_std' if args.noise == 'std' else ''}"
            out_dir.mkdir(parents=True, exist_ok=True)
            for seed in args.seeds:
                t0 = time.time()
                set_seed(seed)
                motions = generate(diffusion, gen_data, guidance, n_tokens, args.batch_size, converter)
                minutes = (time.time() - t0) / 60
                result["gen_latents"] = encode_motions(judge, [(x - mean) / (std + EPS) for x in motions], args.batch_size, device)
                ranks = text_ranks(result)
                np.savez(out_dir / f"ranks_seed{seed}.npz", keyids=np.array(keyids), generated=ranks, real=real_ranks)
                if args.save_motions:
                    save_motions(out_dir / f"motions_seed{seed}.npz", args.save_motions, gen_data, motions, texts, keyids, ranks)
                metrics = compute_metrics(result)
                gen_stats = all_stats([motions[i] for i in stats_idx])
                for name in real_stats:
                    metrics[f"motion/{name} generated/real"] = round(float(gen_stats[name].mean() / real_stats[name].mean()), 3)
                limit, metrics["motion/start apart %"] = share_apart(real_stats, gen_stats)
                row = table_row(metrics)
                save_metric(out_dir / f"metrics_{args.judge_dir.name}_epoch{judge_epoch}_seed{seed}.yaml", metrics, metric_str=row)
                runs.append((epoch, guidance, metrics))
                if len(runs) == 1:
                    print(f"real motions -> texts (m2t reference) {[metrics[f'gt_m2t/{r}'] for r in RANKS]} | "
                          f"FID between real halves {metrics['gt_FID_halves']} | "
                          f"chance R@1 {100 / len(unique_texts):.2f} R@10 {1000 / len(unique_texts):.2f}")
                    print(f"sampling noise: {args.noise} | motion measures = generated / real (1 = as the real motions); "
                          f"apart = hands starting more than {limit:.0f} cm apart (real: 5%)")
                    print("epoch guidance seed | m2m R@1,2,3,5,10 & m2t R@1,2,3,5,10 & FID | wrist speed, finger speed, "
                          "start distance, apart | generation time")
                ratios = " ".join(f"{metrics[f'motion/{k} generated/real']:.2f}" for k in (WRIST_SPEED, FINGER_SPEED, START_DISTANCE))
                print(f"{epoch:>5} {guidance:>8} {seed} | {row} | {ratios} {metrics['motion/start apart %']:.0f}% | {minutes:.1f} min", flush=True)

    if len(args.seeds) > 1:
        print("mean ± std over the seeds")
        for epoch, guidance in dict.fromkeys((e, g) for e, g, _ in runs):
            values = [m for e, g, m in runs if (e, g) == (epoch, guidance)]
            print(f"{epoch:>5} {guidance:>8} | " + " ".join(
                f"{k} {np.mean([v[k] for v in values]):.2f}±{np.std([v[k] for v in values]):.2f}"
                for k in ["m2m/R01", "m2m/R03", "m2m/R10", "m2t/R01", "m2t/R03", "m2t/R10", "FID"]))
    print(f"Saved in {args.run_dir / 'metrics' / args.dataset / args.split}")


if __name__ == "__main__":
    main()
