# Does the HandX judge fail on the official HandMDM because of where we place the hands?
# Written for HandFlow (no upstream source). The only thing taken from HandX is the placement rule:
#   https://github.com/handx-project/HandX/blob/main/data/processing/ARCTIC/split_skeleton.py
#
# At frame 0, HandX puts the origin on the right wrist; our conversion (data/bobsl_to_handx.py) puts it
# between the wrists. The judge only saw HandX's placement. Here the same motions are judged with
# both placements: a translation of the whole clip, so the gestures are identical.
#   - real motions, moved to our placement: how much the judge loses because of the placement alone;
#   - generated motions, moved to HandX's placement: do they become recognizable?
#
# Input: motions_seed<S>.npz of handmdm_eval198.py on --split val (200 generated and real motions).
# Nothing is generated again: CPU, a few minutes. Reused as is: the judge, its texts and the ranks of
# handmdm_eval198.py; the candidates are all the texts of the val split, as in the evaluation.
#
#   python handmdm_check_placement.py checkpoints/handmdm/mdm_bobsl3dt_phonology_hms/metrics/handx/val/guidance5.0_epoch299_std/motions_seed1234.npz

import argparse
from pathlib import Path

import numpy as np
import torch

from data.bobsl_to_handx import move_origin
from data.motion_stats import MANO_ROOT
from data.retrieval_dataset import DEFAULT_HANDX, EPS, HandX198D
from handmdm_eval198 import encode_motions, encode_texts, text_ranks
from models.thmr import TextToEmb, load_thmr


def parse_args():
    parser = argparse.ArgumentParser(description="Effect of the origin of the clips on the HandX judge.")
    parser.add_argument("motions", type=Path, help="motions_seed<S>.npz of handmdm_eval198.py, HandX val")
    parser.add_argument("--judge-dir", type=Path, default=Path("checkpoints/tmr198d/handx"))
    parser.add_argument("--judge-ckpt", default="epoch=74")
    parser.add_argument("--handx-dir", type=Path, default=DEFAULT_HANDX)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    data = dict(np.load(args.motions))
    judge, judge_cfg, epoch = load_thmr(args.judge_dir, args.judge_ckpt, device=args.device)
    text_model = TextToEmb(judge_cfg["data"]["text_to_token_emb"]["modelname"], device=args.device)
    stats = dict(np.load(args.judge_dir / "motion_stats.npz"))
    mean, std = torch.as_tensor(stats["mean"]), torch.as_tensor(stats["std"])

    # Candidates: the first text of every val clip, as in handmdm_eval198.py
    train_cfg = judge_cfg["train"]
    val = HandX198D("val", root=args.handx_dir, val_size=train_cfg["handx_val_size"], seed=train_cfg["seed"], stats=stats)
    val.is_training = False
    unique_texts = np.unique([val[i]["text"] for i in range(len(val))])
    missing = set(data["texts"]) - set(unique_texts)
    if missing:
        raise SystemExit(f"{len(missing)} texts are not in HandX val: is {args.motions} a HandX val file?")
    text_latents = encode_texts(judge, text_model, unique_texts, args.batch_size, args.device)

    motions = {side: [x[:n] for x, n in zip(data[side], data["length"])] for side in ("real", "generated")}
    start = np.array([x[0, 99:102] + MANO_ROOT["right"] for x in motions["real"]])
    print(f"{len(data['length'])} clips, {len(unique_texts)} candidate texts, judge {args.judge_dir} epoch {epoch}")
    print(f"real clips: right wrist to origin at frame 0, median {100 * np.median(np.linalg.norm(start, axis=1)):.1f} cm "
          "(0 = HandX's rule confirmed)")
    print(f"chance: R@1 {100 / len(unique_texts):.2f} R@10 {1000 / len(unique_texts):.2f}, median rank {len(unique_texts) / 2:.0f}\n")
    print(f"{'motions':12s}{'origin at frame 0':38s}{'R@1':>8s}{'R@10':>8s}{'median rank':>14s}")
    for side in ("real", "generated"):
        for origin in (None, "midpoint", "right_wrist"):
            moved = [x if origin is None else move_origin(x, origin) for x in motions[side]]
            normalized = [(torch.as_tensor(x) - mean) / (std + EPS) for x in moved]
            ranks = text_ranks({"gen_latents": encode_motions(judge, normalized, args.batch_size, args.device),
                                "text_latents": text_latents, "unique_texts": unique_texts, "texts": data["texts"]})
            name = {None: "as evaluated", "midpoint": "between the wrists (our conversion)", "right_wrist": "right wrist (HandX)"}[origin]
            print(f"{side:12s}{name:38s}{100 * np.mean(ranks <= 1):8.1f}{100 * np.mean(ranks <= 10):8.1f}{np.median(ranks):14.0f}")
            if side == "generated" and origin is None:
                print(f"{'':12s}(same ranks as in the evaluation: {100 * np.mean(ranks == data['rank_m2t']):.0f}% of the clips)")


if __name__ == "__main__":
    main()
