# Written for HandFlow (no upstream source): simple physical measures of 198D motions, to compare
# generated motions with real ones (handmdm_eval198.py, handmdm_visualize198.py).
#   - speed and acceleration of the wrists and of the finger rotations: speed far below the real
#     one = motions too static, acceleration far above it = trembling;
#   - where the hands start: distance between the wrists, and of their midpoint to the origin, at
#     the first frame. The text does not give the start position, so one clip may differ from the
#     real one, but the distributions should match.

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from data.mano import rotation_6d_to_matrix, split_mano_6d

FPS = 30
# Wrist = transl + root joint of the MANO rest pose. Mean hand (betas = 0), in meters: the real
# betas move it by a few mm, negligible here.
MANO_ROOT = {"left": np.array([-0.0957, 0.0064, 0.0062]), "right": np.array([0.0957, 0.0064, 0.0062])}
WRIST_SPEED, FINGER_SPEED = "wrist speed (cm/s)", "finger speed (deg/s)"
START_DISTANCE = "start: wrist to wrist (cm)"


def motion_stats(x):
    """Mean speeds and accelerations over both hands, and start position, of one [T, 198] motion."""
    parts = split_mano_6d(np.asarray(x, dtype=np.float32))
    values = {WRIST_SPEED: [], "wrist acceleration (m/s2)": [], FINGER_SPEED: [], "finger acceleration (rad/s2)": []}
    for side in ("left", "right"):
        velocity = np.diff(parts[f"{side}_trans"], axis=0) * FPS  # m/s (the wrist moves with transl)
        values[WRIST_SPEED].append(100 * np.linalg.norm(velocity, axis=-1).mean())
        values["wrist acceleration (m/s2)"].append(np.linalg.norm(np.diff(velocity, axis=0) * FPS, axis=-1).mean())
        R = rotation_6d_to_matrix(torch.as_tensor(parts[f"{side}_rotation_6d"][:, 1:])).numpy()  # 15 finger joints
        step = np.swapaxes(R[:-1], -1, -2) @ R[1:]
        omega = Rotation.from_matrix(step.reshape(-1, 3, 3)).as_rotvec().reshape(len(R) - 1, 15, 3) * FPS  # rad/s
        values[FINGER_SPEED].append(np.degrees(np.linalg.norm(omega, axis=-1)).mean())
        values["finger acceleration (rad/s2)"].append(np.linalg.norm(np.diff(omega, axis=0) * FPS, axis=-1).mean())
    out = {name: float(np.mean(v)) for name, v in values.items()}
    left, right = (parts[f"{side}_trans"][0] + MANO_ROOT[side] for side in ("left", "right"))
    out[START_DISTANCE] = 100 * float(np.linalg.norm(right - left))
    out["start: wrists to origin (cm)"] = 100 * float(np.linalg.norm((left + right) / 2))
    return out


def all_stats(motions):
    """{measure: array over the motions}. An acceleration needs 3 frames: shorter ones are skipped."""
    stats = [motion_stats(x) for x in motions if len(x) >= 3]
    return {name: np.array([s[name] for s in stats]) for name in stats[0]}


def share_apart(real, generated):
    """Share of generated motions whose hands start farther apart than 95% of the real ones."""
    limit = np.percentile(real[START_DISTANCE], 95)
    return float(limit), 100 * float(np.mean(generated[START_DISTANCE] > limit))
