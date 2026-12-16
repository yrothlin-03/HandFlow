# Written for HandFlow (no upstream source): checks the BOBSL3DT -> HandX conversion
# (data/bobsl_to_handx.py) on real clips, and saves a few GIFs to look at.
#   python -m data.check_bobsl_to_handx [--n 50] [--gifs 4]
# Printed checks:
#   [1] angle of the SMPL-X -> MANO hand frame offset (expected small)
#   [2] MANO joints from our 198D vs SMPL-X hand joints (only bone lengths differ: a few mm)
#   [3] frame-0 directions, to compare with the same numbers measured on HandX
#       (data/check_handx_conventions.py: x ~ (0.73, 0, 0.12), y ~ (0.06, 0.68, -0.15))
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from data import Mano3DPlot
from data.bobsl3dt_loader import DEFAULT_ROOT, LmdbMotionLoader, read_split
from data.bobsl_to_handx import DST_FPS, BobslToHandX
from data.mano import rotation_6d_to_matrix, split_mano_6d

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="bobsl3dt_test_manually_cleaned_phon_ms")
    parser.add_argument("--split", default="test_seen")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--gifs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "bobsl_to_handx")
    args = parser.parse_args()

    convert = BobslToHandX()
    print("[1] hand frame offset SMPL-X -> MANO (degrees): "
          + ", ".join(f"{s} {np.degrees(Rotation.from_matrix(d).magnitude()):.1f}"
                      for s, d in convert.offset.items()))

    # Annotations + LMDB directly (the BOBSL3DT dataset would also load CLIP for the texts)
    ann_dir = DEFAULT_ROOT / "annotations" / args.dataset
    annotations = json.load(open(ann_dir / "annotations.json"))
    keyids = [k for k in read_split(ann_dir, args.split) if k in annotations]
    loader = LmdbMotionLoader(DEFAULT_ROOT / "motions" / "lmdb--bobsl3dt")
    plot = Mano3DPlot(fps=DST_FPS)
    args.out.mkdir(parents=True, exist_ok=True)
    errors, x_dir, y_dir, lengths = [], [], [], []
    for i in np.linspace(0, len(keyids) - 1, min(args.n, len(keyids))).astype(int):
        keyid = keyids[i]
        a = annotations[keyid]["annotations"][0]
        motion = loader(annotations[keyid]["path"], a["start"], a["end"])
        out = convert(motion["x"])
        errors.append((out["left_joint_error_mm"], out["right_joint_error_mm"]))
        lengths.append((motion["length"], out["length"]))

        parts = split_mano_6d(out["x"])
        lw, rw = parts["left_trans"][0], parts["right_trans"][0]
        x_dir.append((rw - lw) / np.linalg.norm(rw - lw))
        y_dir.append(np.mean([middle_direction(convert, side, out["x"][0]) for side in ("left", "right")], 0))

        if len(lengths) <= args.gifs:
            animation = plot.animate_features(out["x"], np.zeros(10), np.zeros(10),
                                              title=a["text"][:60])
            path = plot.save_gif(animation, args.out / f"{keyid}.gif")
            print(f"    gif: {path} | {a['text'][:80]}")

    errors = np.array(errors)
    print(f"\n{len(errors)} clips of {args.dataset}/{args.split}")
    print(f"    frames 25 fps -> 30 fps: e.g. {lengths[:5]}")
    print(f"[2] MANO vs SMPL-X hand joints (mm): left {errors[:, 0].mean():.1f} "
          f"(max {errors[:, 0].max():.1f}), right {errors[:, 1].mean():.1f} (max {errors[:, 1].max():.1f})")
    print("[3] frame-0 directions (HandX: x ~ (0.73, 0, 0.12), y ~ (0.06, 0.68, -0.15)):")
    print(f"    left->right wrist: {np.round(np.mean(x_dir, 0), 3)} (std {np.round(np.std(x_dir, 0), 3)})")
    print(f"    wrist->middle finger: {np.round(np.mean(y_dir, 0), 3)} (std {np.round(np.std(y_dir, 0), 3)})")


def middle_direction(convert, side, frame):
    """Direction wrist -> middle finger base (MANO joint 4) for one frame of 198D."""
    parts = split_mano_6d(frame[None])
    rot = rotation_6d_to_matrix(torch.as_tensor(parts[f"{side}_rotation_6d"])).numpy()[0]
    joints = convert._mano_joints(side, Rotation.from_matrix(rot[0]).as_rotvec()[None],
                                  Rotation.from_matrix(rot[1:]).as_rotvec()[None],
                                  parts[f"{side}_trans"])[0]
    d = joints[4] - joints[0]
    return d / np.linalg.norm(d)


if __name__ == "__main__":
    main()
