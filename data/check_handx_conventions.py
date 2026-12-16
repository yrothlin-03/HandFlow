# Written for HandFlow (no upstream source): measures the conventions of the raw HandX
# files that the BOBSL3DT -> 198D conversion must match, instead of guessing them.
#   python -m data.check_handx_conventions [--split test] [--n 50]
#
# For each sequence, MANO is run on the released parameters ({split}_mano.npz) and its
# 21 joints are compared to the released canonical positions ({split}_can_pos_*.npz):
#   - flat_hand_mean True vs False: which one reproduces the positions (error ~0)?
#   - the error with x and y negated (HandX's canonicalize_pose.py negates them on the
#     skeleton): are MANO parameters and positions in the same frame?
# Then, on the positions: units (wrist-to-wrist distance), and the first-frame axes and
# origin that the HandX paper describes (App. A.2): x = left wrist -> right wrist,
# y = wrists -> fingertips, z = up.
import argparse
import inspect
import io
import zipfile
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 16 MANO joints, then fingertip vertices (thumb, index, middle, ring, pinky),
# as in HandX data/processing/ARCTIC/mano_to_skeleton.py
TIP_VERTICES = [745, 333, 444, 555, 672]


def load_smplx():
    # smplx loads the MANO .pkl through chumpy, which needs these old numpy names
    # (same workaround as data/3d_mano_plot.py)
    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec
    for name, value in {"bool": np.bool_, "int": int, "float": float, "complex": complex,
                        "object": object, "str": str, "unicode": str}.items():
        if name not in np.__dict__:
            setattr(np, name, value)
    import smplx
    return smplx


def read_item(archive, key):
    return np.load(io.BytesIO(archive.read(f"{key}.npy")), allow_pickle=True).item()


def mano_joints(model, pose, trans, shape):
    pose, trans, shape = (torch.as_tensor(a, dtype=torch.float32) for a in (pose, trans, shape))
    with torch.no_grad():
        out = model(betas=shape, global_orient=pose[:, :3], hand_pose=pose[:, 3:], transl=trans)
    return torch.cat([out.joints[:, :16], out.vertices[:, TIP_VERTICES]], dim=1).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "datasets" / "HandX")
    parser.add_argument("--mano-dir", type=Path, default=PROJECT_ROOT / "datasets" / "mano_v1_2" / "models")
    parser.add_argument("--split", default="test")
    parser.add_argument("--n", type=int, default=50)
    args = parser.parse_args()

    smplx = load_smplx()
    models = {(flat, right): smplx.MANO(str(args.mano_dir), is_rhand=right, use_pca=False,
                                         flat_hand_mean=flat, batch_size=60)
              for flat in (True, False) for right in (False, True)}

    errors = {(flat, flip): [] for flat in (True, False) for flip in (False, True)}
    wrist_dist, x_axis, y_axis, origin, lengths = [], [], [], [], []
    with zipfile.ZipFile(args.root / f"{args.split}_can_pos_all_wotextfeat.npz") as pos_zip, \
            zipfile.ZipFile(args.root / f"{args.split}_mano.npz") as mano_zip:
        keys = sorted((Path(n).stem for n in pos_zip.namelist() if n.endswith(".npy")), key=int)
        idx = np.linspace(0, len(keys) - 1, min(args.n, len(keys))).astype(int)
        for key in (keys[i] for i in idx):
            pos = np.asarray(read_item(pos_zip, key)["motion"], dtype=np.float32)  # [T, 2, 21, 3], 0 = left
            mano = read_item(mano_zip, key)
            T = len(pos)
            lengths.append(T)

            for flat in (True, False):
                for side, right in (("left", False), ("right", True)):
                    model = models[(flat, right)]
                    if T != 60:
                        model = smplx.MANO(str(args.mano_dir), is_rhand=right, use_pca=False,
                                           flat_hand_mean=flat, batch_size=T)
                    j = mano_joints(model, mano[f"{side}_pose"], mano[f"{side}_trans"], mano[f"{side}_shape"])
                    gt = pos[:, int(right)]
                    errors[(flat, False)].append(np.linalg.norm(j - gt, axis=-1).mean())
                    j_flip = j * np.array([-1, -1, 1], dtype=np.float32)
                    errors[(flat, True)].append(np.linalg.norm(j_flip - gt, axis=-1).mean())

            lw, rw = pos[0, 0, 0], pos[0, 1, 0]
            wrist_dist.append(np.linalg.norm(rw - lw))
            x_axis.append((rw - lw) / np.linalg.norm(rw - lw))
            tips = pos[0, :, 16:].mean(axis=(0, 1))
            y_axis.append((tips - (lw + rw) / 2) / np.linalg.norm(tips - (lw + rw) / 2))
            origin.append((lw + rw) / 2)

    print(f"{len(lengths)} sequences of {args.split} | lengths: min {min(lengths)}, max {max(lengths)}\n")
    print("[1] MANO(params) vs released positions, mean joint error (same unit as the positions):")
    for (flat, flip), e in errors.items():
        print(f"    flat_hand_mean={flat!s:<5} x,y negated={flip!s:<5} -> {np.mean(e):.4f} (max {np.max(e):.4f})")
    print(f"\n[2] units: frame-0 wrist-to-wrist distance mean {np.mean(wrist_dist):.3f} "
          f"(~0.2-0.5 means meters)")
    print("[3] frame-0 axes, averaged (paper: x = (1,0,0), y = (0,1,0)):")
    print(f"    left->right wrist direction: {np.round(np.mean(x_axis, 0), 3)} "
          f"(std {np.round(np.std(x_axis, 0), 3)})")
    print(f"    wrists->fingertips direction: {np.round(np.mean(y_axis, 0), 3)} "
          f"(std {np.round(np.std(y_axis, 0), 3)})")
    print(f"[4] frame-0 wrist midpoint (origin?): mean {np.round(np.mean(origin, 0), 3)} "
          f"std {np.round(np.std(origin, 0), 3)}")


if __name__ == "__main__":
    main()
