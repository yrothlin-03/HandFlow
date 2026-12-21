# Written for HandFlow: text-motion datasets in the 198D (HandX) format, to train our retrieval
# model (tmr_train.py) on BOBSL3DT and HandX. They follow TMR's TextMotionDataset:
#   https://github.com/Mathux/TMR/blob/master/src/data/text_motion.py
#
# Kept from TMR (same behaviour):
#   - one sample per keyid; a random annotation (text, or HandX paraphrase) at train time, the
#     first one otherwise;
#   - BOBSL3DT annotations shorter than min_seconds or longer than max_seconds are dropped,
#     except on test splits ("otherwise it is not fair for everyone"), and keyids left without
#     any (HandX clips all last 2 s);
#   - motions normalized with the mean / std of the train frames: (x - mean) / (std + 1e-12).
# Written here (different from TMR):
#   - motions are read from our 198D LMDBs: BOBSL3DT from data/convert_bobsl3dt.py (key =
#     segment_key(...)), HandX from data/handx_preprocessor.py (key = "train/00000012"; text =
#     "Left hand: ... Right hand: ... Interaction: ...", whole, DistilBERT reads 512 tokens);
#   - BOBSL3DT annotations are kept as compact numpy arrays, not as the json dict:
#     annotations.json takes several GB in Python, and every DataLoader worker would copy it;
#   - BOBSL3DT annotations whose extract is missing from the LMDB (2 failed segments) are dropped;
#   - HandX has no val split: a fixed random set of val_size train clips is held out as val;
#   - common normalization: mean / std over the train frames of all datasets (combine_stats);
#   - SingleSourceBatchSampler: each batch comes from one dataset, so that the contrastive
#     negatives of a sample come from its own domain (R@k is measured inside one test set);
#   - texts are returned as strings: tmr_train.py computes their DistilBERT / MPNet embeddings
#     on the GPU instead of reading precomputed files.

import math
import os
import pickle
from pathlib import Path

import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from data.bobsl3dt_loader import DEFAULT_ROOT
from data.convert_bobsl3dt import DEFAULT_OUT, TEST_ANNOTATIONS, TRAIN_ANNOTATIONS, load_annotations
from data.handx_loader import load_config, resolve_path
from models.thmr import collate_x_dict

EPS = 1e-12  # TMR's Normalizer
DEFAULT_HANDX = resolve_path(load_config()["paths"]["output"])  # datasets/preprocessed/handx_v2
_ENVS = {}


def lmdb_env(path):
    """Read handle used by __getitem__, one per process. py-lmdb refuses to open an environment
    twice in a process, and a handle must not cross a fork: each DataLoader worker opens its own."""
    key = (path, os.getpid())
    if key not in _ENVS:
        _ENVS[key] = lmdb.open(path, readonly=True, lock=False, readahead=False)
    return _ENVS[key]


def read_lmdb(path, read):
    """read(txn) with the process handle if it exists, else with a temporary one, closed at once:
    a handle left open before the DataLoader forks would block the workers' own open."""
    if (path, os.getpid()) in _ENVS:
        with lmdb_env(path).begin() as txn:
            return read(txn)
    env = lmdb.open(path, readonly=True, lock=False, readahead=False)
    try:
        with env.begin() as txn:
            return read(txn)
    finally:
        env.close()


def read_keyids(data_dir, split):
    return (Path(data_dir) / "splits" / f"{split}.txt").read_text().split()


def combine_stats(stats_list):
    """Mean / std over the union of the train frames of several datasets (frame-weighted)."""
    frames = np.array([float(s["frames"]) for s in stats_list])
    means = np.stack([np.asarray(s["mean"], np.float64) for s in stats_list])
    squares = np.stack([np.asarray(s["std"], np.float64) ** 2 for s in stats_list]) + means ** 2
    weights = (frames / frames.sum())[:, None]
    mean = (weights * means).sum(0)
    std = np.sqrt(np.maximum((weights * squares).sum(0) - mean ** 2, 0))
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32), "frames": frames.sum()}


class _Normalized(Dataset):
    def set_stats(self, stats):
        self.mean = torch.as_tensor(np.asarray(stats["mean"]), dtype=torch.float32)
        self.std = torch.as_tensor(np.asarray(stats["std"]), dtype=torch.float32)

    def _sample(self, x, text, keyid):
        x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        x = (x - self.mean) / (self.std + EPS)
        return {"motion_x_dict": {"x": x, "length": len(x)}, "text": text, "keyid": keyid, "dataset": self.name}


class Bobsl198D(_Normalized):
    name = "bobsl3dt"
    eval_splits = ["test_seen", "test_unseen"]  # splits evaluated by tmr_train.py --eval-test
    # TMR's filtering of wrong negatives (models/thmr/losses.py, metrics.py), THMR's values:
    threshold_selfsim = 0.80  # training: a negative whose text has MPNet cosine > 2 * 0.80 - 1 = 0.6 is removed
    threshold_selfsim_metrics = 0.95  # val R@k: texts with MPNet cosine >= 0.95 count as correct

    def __init__(self, split, root=DEFAULT_ROOT, data_dir=DEFAULT_OUT, min_seconds=0.0, max_seconds=3.0,
                 keyids=None, stats=None):
        self.split = split
        self.is_training = split == "train"
        self.lmdb_path = str(Path(data_dir) / "lmdb")

        def header(txn):
            return set(txn.cursor().iternext(keys=True, values=False)), pickle.loads(txn.get(b"__statistics__"))
        present, self.source_stats = read_lmdb(self.lmdb_path, header)  # stats over the BOBSL3DT train frames
        self.set_stats(self.source_stats if stats is None else stats)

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
        with lmdb_env(self.lmdb_path).begin() as txn:
            record = pickle.loads(txn.get(self.segments[self.ann_segment[j]]))
        return self._sample(record["x"], self.texts[self.ann_text[j]], str(self.keyids[index]))


class HandX198D(_Normalized):
    name = "handx"
    eval_splits = ["val", "test"]  # val (held-out train clips): reference for the test
    # No filtering of wrong negatives: the HandX texts follow one long template ("Left hand: ...
    # Right hand: ... Interaction: ..."), so any two clips have MPNet cosine 0.86-0.94
    # (data/check_text_similarity.py). With THMR's thresholds every negative would be removed
    # (contrastive loss = 0, nothing learned) and ~4% of the val texts would count as correct.
    threshold_selfsim = None
    threshold_selfsim_metrics = None  # val R@k on the exact text, as in the test

    def __init__(self, split, root=DEFAULT_HANDX, val_size=2048, seed=1234, stats=None):
        self.split = split
        self.is_training = split == "train"
        self.lmdb_path = str(root)
        source = "test" if split == "test" else "train"

        def header(txn):
            return pickle.loads(txn.get(b"__statistics__")), pickle.loads(txn.get(f"__keys__/{source}".encode()))
        statistics, keys = read_lmdb(self.lmdb_path, header)
        self.source_stats = {"mean": statistics["mean"], "std": statistics["std"], "frames": statistics["count"]}
        self.set_stats(self.source_stats if stats is None else stats)

        if split in ("train", "val"):  # fixed held-out clips, the same for every run with this seed
            held_out = set(np.random.default_rng(seed).choice(len(keys), size=min(val_size, len(keys)), replace=False))
            keys = [k for i, k in enumerate(keys) if (i in held_out) == (split == "val")]
        self.keys = np.array(keys)
        print(f"{self.name} {split}: {len(self.keys)} clips", flush=True)

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        key = str(self.keys[index])
        with lmdb_env(self.lmdb_path).begin() as txn:
            record = pickle.loads(txn.get(key.encode()))
        texts = record["texts"]
        j = np.random.randint(len(texts)) if self.is_training else 0
        return self._sample(np.asarray(record["x"])[: record["length"]], texts[j], key)


class SingleSourceBatchSampler(Sampler):
    """Batches over a ConcatDataset, each drawn from a single dataset. Each epoch, every sample
    once; the batches of all datasets are shuffled together."""

    def __init__(self, sizes, batch_size, seed=1234):
        self.sizes, self.batch_size, self.seed, self.epoch = list(sizes), batch_size, seed, 0
        self.offsets = np.cumsum([0] + self.sizes[:-1])

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        batches = []
        for offset, size in zip(self.offsets, self.sizes):
            order = offset + rng.permutation(size)
            batches += [order[i:i + self.batch_size].tolist() for i in range(0, size, self.batch_size)]
        return iter([batches[i] for i in rng.permutation(len(batches))])

    def __len__(self):
        return sum(math.ceil(size / self.batch_size) for size in self.sizes)


def collate_text_motion(batch):
    # same output as TMR's collate_text_motion, texts kept as strings, + the batch's dataset
    datasets = {b["dataset"] for b in batch}
    assert len(datasets) == 1, f"batch mixes datasets {datasets}: use SingleSourceBatchSampler"
    return {
        "dataset": datasets.pop(),
        "motion_x_dict": collate_x_dict([b["motion_x_dict"] for b in batch]),
        "text": [b["text"] for b in batch],
        "keyid": [b["keyid"] for b in batch],
    }
