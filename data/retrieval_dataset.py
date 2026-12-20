# Written for HandFlow: text-motion dataset in the 198D (HandX) format, to train our retrieval
# model (tmr_train.py). It follows TMR's TextMotionDataset:
#   https://github.com/Mathux/TMR/blob/master/src/data/text_motion.py
#
# Kept from TMR (same behaviour):
#   - one sample per keyid; a random annotation (text + extract) at train time, the first one
#     otherwise;
#   - annotations shorter than min_seconds or longer than max_seconds are dropped, except on
#     test splits ("otherwise it is not fair for everyone"), and keyids left without any;
#   - motions normalized with the mean / std of the train frames: (x - mean) / (std + 1e-12).
# Written here (different from TMR):
#   - motions are read from our 198D LMDB (data/convert_bobsl3dt.py), key = segment_key(...);
#   - the annotations are kept as compact numpy arrays, not as the json dict: annotations.json
#     takes several GB in Python, and every DataLoader worker would end up copying it;
#   - annotations whose extract is missing from the LMDB (the 2 failed segments) are dropped;
#   - texts are returned as strings: tmr_train.py computes their DistilBERT / MPNet embeddings
#     on the GPU instead of reading precomputed files.

import os
import pickle
from pathlib import Path

import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset

from data.bobsl3dt_loader import DEFAULT_ROOT
from data.convert_bobsl3dt import DEFAULT_OUT, TEST_ANNOTATIONS, TRAIN_ANNOTATIONS, load_annotations
from models.thmr import collate_x_dict

EPS = 1e-12  # TMR's Normalizer
_ENVS = {}  # LMDB refuses to open the same environment twice in a process: one per (path, pid)


def open_lmdb(path):
    # a handle must not cross a fork: DataLoader workers (other pid) open their own
    key = (path, os.getpid())
    if key not in _ENVS:
        _ENVS[key] = lmdb.open(path, readonly=True, lock=False, readahead=False)
    return _ENVS[key]


def read_keyids(data_dir, split):
    return (Path(data_dir) / "splits" / f"{split}.txt").read_text().split()


class Bobsl198D(Dataset):
    name = "bobsl3dt"

    def __init__(self, split, root=DEFAULT_ROOT, data_dir=DEFAULT_OUT, min_seconds=0.0, max_seconds=3.0,
                 keyids=None, stats=None):
        self.split = split
        self.is_training = split == "train"
        self.lmdb_path = str(Path(data_dir) / "lmdb")

        with open_lmdb(self.lmdb_path).begin() as txn:
            present = set(txn.cursor().iternext(keys=True, values=False))
            if stats is None:
                stats = pickle.loads(txn.get(b"__statistics__"))
        self.mean = torch.as_tensor(stats["mean"], dtype=torch.float32)
        self.std = torch.as_tensor(stats["std"], dtype=torch.float32)

        keyids = read_keyids(data_dir, split) if keyids is None else keyids
        annotations = load_annotations(TEST_ANNOTATIONS if split.startswith("test") else TRAIN_ANNOTATIONS, root)
        filter_durations = "test" not in split
        text_index, segment_index = {}, {}
        ann_text, ann_segment, offsets, kept = [], [], [0], []
        self.dropped = {"duration": 0, "missing": 0}
        for keyid in keyids:
            entry = annotations.get(keyid)
            if entry is None:
                continue
            episode, n = Path(entry["path"]).stem, 0
            for a in entry["annotations"]:
                if filter_durations and not (max_seconds >= a["end"] - a["start"] >= min_seconds):
                    self.dropped["duration"] += 1
                    continue
                key = f"{episode}/{a['start']:.3f}-{a['end']:.3f}".encode()  # = segment_key(...)
                if key not in present:
                    self.dropped["missing"] += 1
                    continue
                ann_text.append(text_index.setdefault(a["text"], len(text_index)))
                ann_segment.append(segment_index.setdefault(key, len(segment_index)))
                n += 1
            if n:
                kept.append(keyid)
                offsets.append(offsets[-1] + n)
        del annotations, present

        self.keyids = np.array(kept)
        self.offsets = np.array(offsets, dtype=np.int64)
        self.ann_text = np.array(ann_text, dtype=np.int32)
        self.ann_segment = np.array(ann_segment, dtype=np.int32)
        self.texts = list(text_index)
        self.segments = np.array(list(segment_index))  # fixed-width bytes, no per-key Python object
        print(f"{self.name} {split}: {len(self.keyids)} keyids, {len(self.ann_text)} annotations, "
              f"{len(self.texts)} unique texts, {len(self.segments)} extracts | dropped: {self.dropped}", flush=True)

    def __len__(self):
        return len(self.keyids)

    def __getitem__(self, index):
        begin, end = self.offsets[index], self.offsets[index + 1]
        j = begin + (np.random.randint(end - begin) if self.is_training else 0)
        with open_lmdb(self.lmdb_path).begin() as txn:
            record = pickle.loads(txn.get(self.segments[self.ann_segment[j]]))
        x = torch.from_numpy(record["x"].astype(np.float32))
        x = (x - self.mean) / (self.std + EPS)
        return {
            "motion_x_dict": {"x": x, "length": len(x)},
            "text": self.texts[self.ann_text[j]],
            "keyid": str(self.keyids[index]),
        }


def collate_text_motion(batch):
    # same output as TMR's collate_text_motion, texts kept as strings
    return {
        "motion_x_dict": collate_x_dict([b["motion_x_dict"] for b in batch]),
        "text": [b["text"] for b in batch],
        "keyid": [b["keyid"] for b in batch],
    }
