# Written for HandFlow: converts BOBSL3DT / HandMDM motions (SMPL-X, 274D, 25 fps) to the
# HandX format (two MANO hands, 198D, 30 fps). Design and measurements: docs/axis1.md §3.
#
# Reused, not rewritten:
#   - 274D layout and decoding (6D stored transposed, 8 lower-body joints set to zero):
#     https://github.com/leorebensabath/HandMDM/blob/main/prepare/motion_feats_to_smpl.py
#     (HandMDM negates the axis-angle; we transpose the matrix, which is the same rotation)
#   - SMPL-X and MANO forward kinematics: the `smplx` package (SMPLXLayer, MANO)
#   - 6D <-> matrix and the 198D layout: data/mano.py (HandX preprocessing)
# Written here: the global wrist rotations along the SMPL-X chain, the SMPL-X -> MANO hand
# frame offset, the canonical frame, the MANO translation and the 25 -> 30 fps resampling.
import inspect
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from .mano import MANO_HAND_DIM, matrix_to_rotation_6d, rotation_6d_to_matrix
from .motion_stats import MANO_ROOT

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SMPLX = PROJECT_ROOT / "datasets" / "smplx" / "SMPLX_NEUTRAL.npz"
DEFAULT_MANO_DIR = PROJECT_ROOT / "datasets" / "mano_v1_2" / "models"

SRC_FPS, DST_FPS = 25, 30
# body_pose entries (21 joints, pelvis excluded) present in the 274D; the 8 others (hips,
# knees, ankles, feet) are zero (motion_feats_to_smpl.py: body_pose_lower_joints)
BODY_KEPT = [2, 5, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
# SMPL-X joint indices (smplx.joint_names.JOINT_NAMES)
WRIST = {"left": 20, "right": 21}
FINGERS = {"left": list(range(25, 40)), "right": list(range(40, 55))}
# SMPL-X axes (global_orient = 0): x = body's left, y = up, z = forward.
# HandX axes: x = left -> right, y = forward (towards the fingers), z = up.
SMPLX_TO_HANDX = np.array([[-1.0, 0.0, 0.0],
                           [0.0, 0.0, 1.0],
                           [0.0, 1.0, 0.0]])


def _import_smplx():
    # chumpy (needed to read MANO .pkl) uses names removed from recent numpy/python
    # (same workaround as data/3d_mano_plot.py)
    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec
    for name, value in {"bool": np.bool_, "int": int, "float": float, "complex": complex,
                        "object": object, "str": str, "unicode": str}.items():
        if name not in np.__dict__:
            setattr(np, name, value)
    import smplx
    return smplx


def kabsch(source, target):
    """Rotation D minimizing |D @ source_i - target_i| (points as rows, already centred)."""
    h = source.T @ target
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def as_rotvec(matrices):
    shape = matrices.shape[:-2]
    return Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_rotvec().reshape(*shape, 3)


def as_matrix(rotvecs):
    shape = rotvecs.shape[:-1]
    return Rotation.from_rotvec(rotvecs.reshape(-1, 3)).as_matrix().reshape(*shape, 3, 3)


class BobslToHandX:
    def __init__(self, smplx_path=DEFAULT_SMPLX, mano_dir=DEFAULT_MANO_DIR):
        smplx = _import_smplx()
        # SMPLXLayer takes rotation matrices and adds no mean pose: hands are absolute,
        # as in BOBSL3DT (HandMDM renders it with flat_hand_mean=True)
        self.smplx = smplx.SMPLXLayer(str(smplx_path), num_betas=10).eval()
        self.parents = self.smplx.parents.numpy()
        # HandX uses flat_hand_mean=False (measured, docs/axis1.md §3)
        self.mano = {side: smplx.MANO(str(mano_dir), is_rhand=side == "right", use_pca=False,
                                      flat_hand_mean=False).eval()
                     for side in ("left", "right")}
        self.hand_mean = {side: self.mano[side].pose_mean[3:].numpy().reshape(15, 3)
                          for side in self.mano}

        # Rest pose of both models (zero shape): hand frame offset D (SMPL-X hand = D @ MANO
        # hand) and MANO root joint (wrist = root + transl)
        rest = self._smplx_joints(np.tile(np.eye(3), (1, 55, 1, 1)))[0]
        self.offset, self.mano_root = {}, {}
        for side in ("left", "right"):
            joints = self._mano_joints(side, np.zeros((1, 3)), -self.hand_mean[side][None],
                                       np.zeros((1, 3)))[0]
            self.mano_root[side] = joints[0]
            smplx_hand = rest[FINGERS[side]] - rest[WRIST[side]]
            self.offset[side] = kabsch(joints[1:] - joints[0], smplx_hand)

    # ------------------------------------------------------------------ forward kinematics

    def _smplx_joints(self, rotations):
        """rotations [T, 55, 3, 3] in the SMPL-X joint order -> joints [T, 55, 3]."""
        r = torch.as_tensor(rotations, dtype=torch.float32)
        with torch.no_grad():
            out = self.smplx(global_orient=r[:, 0:1], body_pose=r[:, 1:22], jaw_pose=r[:, 22:23],
                             leye_pose=r[:, 23:24], reye_pose=r[:, 24:25],
                             left_hand_pose=r[:, 25:40], right_hand_pose=r[:, 40:55])
        return out.joints[:, :55].numpy()

    def _mano_joints(self, side, global_orient, hand_pose, transl):
        """MANO parameters (axis-angle, hand_pose relative to the mean hand) -> 16 joints."""
        t = lambda a: torch.as_tensor(np.asarray(a).reshape(len(a), -1), dtype=torch.float32)
        with torch.no_grad():
            out = self.mano[side](betas=torch.zeros(len(global_orient), 10),
                                  global_orient=t(global_orient), hand_pose=t(hand_pose),
                                  transl=t(transl))
        return out.joints[:, :16].numpy()

    def _global_rotations(self, rotations, upto=22):
        g = np.empty_like(rotations[:, :upto])
        g[:, 0] = rotations[:, 0]
        for i in range(1, upto):
            g[:, i] = g[:, self.parents[i]] @ rotations[:, i]
        return g

    # ------------------------------------------------------------------ conversion

    def decode_274(self, motion):
        """[T, 274] -> local rotation matrices [T, 55, 3, 3] (global orient = identity)."""
        motion = torch.as_tensor(np.asarray(motion), dtype=torch.float32)
        T = len(motion)
        # 6D stored transposed (HandMDM negates the axis-angle, i.e. inverts the rotation)
        mats = rotation_6d_to_matrix(motion[:, :258].reshape(T, 43, 6)).transpose(-1, -2).numpy()
        rotations = np.tile(np.eye(3), (T, 55, 1, 1))
        rotations[:, 1 + np.array(BODY_KEPT)] = mats[:, :13]
        rotations[:, 25:40] = mats[:, 13:28]
        rotations[:, 40:55] = mats[:, 28:43]
        return rotations

    def __call__(self, motion, resample=True, check=True):
        """motion [T, 274] (25 fps) -> dict with x [T', 198] (30 fps) and checks."""
        return self.convert_batch([motion], resample=resample, check=check)[0]

    def convert_batch(self, motions, resample=True, check=False):
        """Several clips at once: frames are independent for the forward kinematics, so
        all the frames go through SMPL-X in one pass (much faster than clip by clip)."""
        lengths = [len(m) for m in motions]
        rotations = self.decode_274(np.concatenate([np.asarray(m) for m in motions]))
        joints = self._smplx_joints(rotations)
        glob = self._global_rotations(rotations)

        # Per-frame quantities, in the canonical axes C (origin set per clip below)
        C = SMPLX_TO_HANDX
        frames = {}
        for side in ("left", "right"):
            D = self.offset[side]
            global_orient = C @ glob[:, WRIST[side]] @ D
            # finger rotations expressed in the MANO joint frames, then relative to the mean hand
            fingers = D.T @ rotations[:, FINGERS[side]] @ D
            hand_pose = as_rotvec(fingers) - self.hand_mean[side]
            frames[side] = (global_orient, hand_pose, joints[:, WRIST[side]])

        outputs, start = [], 0
        for T in lengths:
            clip = slice(start, start + T)
            start += T
            # canonical frame: body axes, origin between the wrists at the clip's frame 0. HandX puts
            # it on the right wrist: move_origin() before giving a converted motion to a HandX judge
            origin = (joints[clip][0, WRIST["left"]] + joints[clip][0, WRIST["right"]]) / 2
            hands, checks = {}, {}
            for side in ("left", "right"):
                global_orient, hand_pose, wrist = (a[clip] for a in frames[side])
                transl = (wrist - origin) @ C.T - self.mano_root[side]
                hands[side] = (global_orient, as_matrix(hand_pose), transl)

                if check:
                    # MANO on our parameters vs SMPL-X hand joints, same frame (meters)
                    mano = self._mano_joints(side, as_rotvec(global_orient), hand_pose, transl)
                    target = (joints[clip][:, [WRIST[side]] + FINGERS[side]] - origin) @ C.T
                    checks[f"{side}_joint_error_mm"] = 1000 * np.linalg.norm(mano - target, axis=-1).mean()

            if resample:
                hands = {side: resample_hand(*hands[side]) for side in hands}
            x = np.concatenate([features_99(*hands[side]) for side in ("left", "right")], axis=-1)
            outputs.append({"x": x.astype(np.float32), "length": len(x), **checks})
        return outputs


def resample_hand(global_orient, hand_pose, transl, src_fps=SRC_FPS, dst_fps=DST_FPS):
    """Linear interpolation of the translation, slerp of the 16 rotations."""
    T = len(transl)
    t_src = np.arange(T) / src_fps
    t_dst = np.arange(0, t_src[-1] + 1e-9, 1 / dst_fps)
    if T == 1:
        return global_orient, hand_pose, transl
    rotations = np.concatenate([global_orient[:, None], hand_pose], axis=1)  # [T, 16, 3, 3]
    out = np.stack([Slerp(t_src, Rotation.from_matrix(rotations[:, j]))(t_dst).as_matrix()
                    for j in range(16)], axis=1)
    transl = np.stack([np.interp(t_dst, t_src, transl[:, k]) for k in range(3)], axis=-1)
    return out[:, 0], out[:, 1:], transl


def features_99(global_orient, hand_pose, transl):
    """One hand in the HandX layout: translation, then 16 rotations in 6D (data/mano.py)."""
    rotations = np.concatenate([global_orient[:, None], hand_pose], axis=1)
    six_d = matrix_to_rotation_6d(torch.as_tensor(rotations, dtype=torch.float32)).numpy()
    return np.concatenate([transl, six_d.reshape(len(transl), 96)], axis=-1)


def move_origin(x, origin):
    """Translate a whole [T, 198] motion (the gesture is unchanged) so that, at frame 0, the origin is
      - "right_wrist": the right wrist, as in HandX's clips (`window - window[0, 1, 0]`,
        https://github.com/handx-project/HandX/blob/main/data/processing/ARCTIC/split_skeleton.py)
      - "midpoint": the middle of the wrists, as in our conversion above."""
    x = np.array(x, dtype=np.float32)
    left, right = slice(0, 3), slice(MANO_HAND_DIM, MANO_HAND_DIM + 3)
    wrists = {"left": x[0, left] + MANO_ROOT["left"], "right": x[0, right] + MANO_ROOT["right"]}
    point = {"right_wrist": wrists["right"], "midpoint": (wrists["left"] + wrists["right"]) / 2}[origin]
    x[:, left] -= point
    x[:, right] -= point
    return x
