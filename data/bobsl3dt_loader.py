# Source:
#   lmdb_key_list, get_frame_feats: https://github.com/leorebensabath/HandMDM/blob/main/src/data/lmdb_utils.py
#   LmdbMotionLoader:               https://github.com/leorebensabath/HandMDM/blob/main/src/data/motion_lmdb.py
#   TextEmbeddings:                 https://github.com/leorebensabath/HandMDM/blob/main/src/data/text.py
#   BOBSL3DT (TextMotionDataset):   https://github.com/leorebensabath/HandMDM/blob/main/src/data/text_motion.py
#   collate_text_motion:            https://github.com/leorebensabath/HandMDM/blob/main/src/data/collate.py
#
# Adaptations:
#   - lmdb_key_list, get_frame_feats, collate functions: verbatim (logic unchanged).
#     get_frame_feats keeps its silent "break" on a missing key: a clip can come out
#     shorter than (end - start) * fps. We keep it for reproduction; BOBSL3DT.load_keyid
#     only reads clips listed in the annotations, which were checked by the authors.
#   - LmdbMotionLoader: the unused arguments (normalizer, umin_s, umax_s, disable) are
#     removed. Motion normalization is done inside GaussianDiffusion, as in HandMDM's configs.
#   - TextEmbeddings: only the reading of the precomputed CLIP embeddings is kept
#     (<annotations>/text_embeddings/ViT-B/32{.npy,_slice.npy,_index.json}). A text that is
#     not precomputed (e.g. "" for classifier-free guidance) is encoded on the fly with our
#     CLIP_wrapper instead of HandMDM's TextToEmb dispatcher. If the .npy file itself is
#     missing (incomplete download), all texts are encoded on the fly, with a warning.
#   - BOBSL3DT: paths come from arguments instead of the hard-coded "datasets/annotations/..."
#     and Hydra; the cluster-specific EXP_DATASET_EW hack and the unused min/max_seconds
#     arguments (never applied in the original) are removed. The rest of load_keyid
#     (first text at test time, random text + condition dropout at train time) is unchanged.

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import lmdb
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, default_collate


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "datasets" / "HandMDM"
FPS = 25.0
NFEATS = 274


# ---------------------------------------------------------------- LMDB access (verbatim)

def lmdb_key_list(episode_name: str, begin_frame: int, end_frame: int) -> List:
    # LMDB frame indices start at 1
    return [f"{Path(episode_name.split('.')[0])}/{frame_idx + 1:07d}.np".encode("ascii")
            for frame_idx in range(begin_frame, end_frame + 1)]


def get_frame_feats(lmdb_keys: List, lmdb_env: lmdb.Environment) -> np.ndarray:
    frames = []
    for key in lmdb_keys:
        try:
            with lmdb_env.begin() as txn:
                frame_feats = txn.get(key)
            frame_feats = np.frombuffer(frame_feats, dtype=np.float16)
            frames.append(frame_feats)
        except Exception:
            break
    return np.array(frames)


class LmdbMotionLoader:
    def __init__(self, base_dir, fps: float = FPS, nfeats: int = NFEATS):
        self.base_dir = str(base_dir)
        self.fps = fps
        self.nfeats = nfeats
        self.lmdb_env = None

    def __call__(self, path, start, end):
        # Opened lazily so that each DataLoader worker gets its own environment
        if self.lmdb_env is None:
            self.lmdb_env = lmdb.open(self.base_dir, readonly=True, lock=False, max_readers=512)

        begin = int(start * self.fps)
        end = int(end * self.fps)
        lmdb_keys = lmdb_key_list(path, begin_frame=begin, end_frame=end - 1)

        motion = get_frame_feats(lmdb_keys, self.lmdb_env)
        motion = torch.from_numpy(motion).to(torch.float)
        return {"x": motion, "length": len(motion)}


# ---------------------------------------------------------------- CLIP text embeddings

class TextEmbeddings:
    def __init__(self, annotations_dir, modelname: str = "ViT-B/32", device: str = "cpu"):
        self.modelname = modelname
        self.device = device
        self.cache = {}
        self.clip = None

        folder = Path(annotations_dir) / "text_embeddings"
        if not (folder / f"{modelname}.npy").exists():
            # e.g. incomplete download: every text is then encoded on the fly with CLIP
            warnings.warn(f"{folder / modelname}.npy not found: CLIP embeddings computed on the fly")
            self.embeddings_index = {}
            return
        self.embeddings_big = torch.from_numpy(
            np.load(folder / f"{modelname}.npy")
        ).to(dtype=torch.float, device=device)
        self.embeddings_slice = np.load(folder / f"{modelname}_slice.npy")
        with open(folder / f"{modelname}_index.json", "rb") as f:
            self.embeddings_index = json.load(f)

    def __contains__(self, text):
        return text in self.embeddings_index

    def __call__(self, text: str) -> Dict:
        # Precomputed in advance
        if text in self:
            begin, end = self.embeddings_slice[self.embeddings_index[text]]
            embedding = self.embeddings_big[begin:end]
            return {"x": embedding, "length": len(embedding)}
        # Not precomputed: encode once with CLIP and cache it
        if text not in self.cache:
            if self.clip is None:
                from models.handmdm import CLIP_wrapper
                self.clip = CLIP_wrapper(self.modelname, device=self.device)
            embedding = self.clip([text]).to(self.device)
            self.cache[text] = {"x": embedding, "length": len(embedding)}
        return self.cache[text]


# ---------------------------------------------------------------- Dataset

def read_split(annotations_dir, split):
    with open(Path(annotations_dir) / "splits" / f"{split}.txt") as f:
        return [line.strip() for line in f]


class BOBSL3DT(Dataset):
    def __init__(
        self,
        annotations_name: str,
        split: str,
        root=DEFAULT_ROOT,
        lmdb_name: str = "lmdb--bobsl3dt",
        device: str = "cpu",
        drop_cond: float = 0.05,
    ):
        root = Path(root)
        self.annotations_dir = root / "annotations" / annotations_name
        self.split = split
        self.is_training = split.startswith("train")
        self.drop_cond = drop_cond

        with open(self.annotations_dir / "annotations.json", "rb") as f:
            self.annotations = json.load(f)
        self.keyids = [k for k in read_split(self.annotations_dir, split) if k in self.annotations]

        self.motion_loader = LmdbMotionLoader(root / "motions" / lmdb_name)
        self.text_encoder = TextEmbeddings(self.annotations_dir, device=device)
        self.nfeats = self.motion_loader.nfeats

    def __len__(self):
        return len(self.keyids)

    def __getitem__(self, index):
        return self.load_keyid(self.keyids[index])

    def load_keyid(self, keyid, index=None):
        annotations = self.annotations[keyid]

        # First text for testing/validation, a random one for training
        if index is None:
            index = np.random.randint(len(annotations["annotations"])) if self.is_training else 0
        annotation = annotations["annotations"][index]
        text = annotation["text"]

        # Condition dropout (classifier-free guidance training)
        if self.is_training and self.drop_cond is not None and np.random.binomial(1, self.drop_cond):
            text = ""

        motion = self.motion_loader(path=annotations["path"], start=annotation["start"], end=annotation["end"])
        return {
            "x": motion["x"],
            "text": text,
            "tx": self.text_encoder(text),
            "tx_uncond": self.text_encoder(""),
            "keyid": keyid,
            "length": motion["length"],
        }


# ---------------------------------------------------------------- Collate (verbatim)

def length_to_mask(length, device=None) -> Tensor:
    if device is None:
        device = "cpu"
    if isinstance(length, list):
        length = torch.tensor(length)
    length = length.to(device)
    max_len = max(length)
    return torch.arange(max_len, device=device).expand(len(length), max_len) < length.unsqueeze(1)


def collate_tensor_with_padding(batch: List[Tensor]) -> Tensor:
    dims = batch[0].dim()
    max_size = [max([b.size(i) for b in batch]) for i in range(dims)]
    canvas = batch[0].new_zeros(size=(len(batch),) + tuple(max_size))
    for i, b in enumerate(batch):
        sub_tensor = canvas[i]
        for d in range(dims):
            sub_tensor = sub_tensor.narrow(d, 0, b.size(d))
        sub_tensor.add_(b)
    return canvas


def collate_text_motion(lst_elements: List, *, device: Optional[str] = None) -> Dict:
    one_el = lst_elements[0]
    keys = one_el.keys()
    other_keys = [key for key in keys if key not in ["x", "tx", "tx_uncond"]]
    batch = {key: default_collate([x[key] for x in lst_elements]) for key in other_keys}

    x = collate_tensor_with_padding([x["x"] for x in lst_elements])
    if device is not None:
        x = x.to(device)
    batch["x"] = x
    batch["mask"] = length_to_mask(batch["length"], device=x.device)

    tx_x = collate_tensor_with_padding([x["tx"]["x"] for x in lst_elements]).to(x.device)
    tx_length = default_collate([x["tx"]["length"] for x in lst_elements]).to(x.device)
    batch["tx"] = {"x": tx_x, "length": tx_length, "mask": length_to_mask(tx_length, device=x.device)}

    # only one is enough
    batch["tx_uncond"] = one_el["tx_uncond"]
    return batch
