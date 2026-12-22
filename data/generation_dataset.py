# Datasets to train HandMDM on our 198D motions (handmdm_train.py, experiments c1-c4).
# Source: TextMotionDataset.load_keyid of HandMDM,
#   https://github.com/leorebensabath/HandMDM/blob/main/src/data/text_motion.py
#   (text statistics: https://github.com/leorebensabath/HandMDM/blob/main/prepare/text_stats.py)
#
# Kept from HandMDM (same behaviour):
#   - a random annotation per keyid at train time, the first one otherwise;
#   - at train time the text is replaced by "" with probability drop_cond (0.05 in HandMDM's
#     BOBSL3DT config), for classifier-free guidance;
#   - sample = {"x" (raw motion, normalized by the model), "text", "tx" (CLIP embeddings),
#     "tx_uncond" (embedding of ""), "keyid", "length"}, collated by HandMDM's
#     collate_text_motion (data/bobsl3dt_loader.py, verbatim);
#   - CLIP ViT-B/32 embeddings read from precomputed files with HandMDM's TextEmbeddings.
# Adaptations:
#   - 198D motions from our LMDBs instead of the 274D BOBSL3DT LMDB: the classes extend those of
#     the 198D evaluator (data/retrieval_dataset.py), so they share its index, its 0-3 s filter
#     and its held-out HandX val clips (no model is trained on them);
#   - HandX text = 3 CLIP tokens, the left / right / interaction fields of one paraphrase
#     (docs/axis1.md §4: the merged text exceeds CLIP's 77 tokens in 90% of the cases);
#     BOBSL3DT keeps one token (its sentence), and "" is one token for both;
#   - merged=True: HandX text = one CLIP token, the merged text of the same paraphrase (cut by CLIP at
#     77 tokens). Only for the models that never saw 3 tokens: official HandMDM, c1 (handmdm_eval198.py);
#   - a "dataset" field, for single-source batches and per-dataset logs;
#   - text_stats(): mean / std of the CLIP tokens seen in training, computed from the data
#     (HandMDM computes them once with prepare/text_stats.py and stores them in files).

import pickle
from pathlib import Path

import numpy as np
import torch

from data.bobsl3dt_loader import DEFAULT_ROOT, TextEmbeddings
from data.convert_bobsl3dt import TEST_ANNOTATIONS, TRAIN_ANNOTATIONS
from data.retrieval_dataset import Bobsl198D, HandX198D, lmdb_env, read_lmdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HANDX_CLIP = PROJECT_ROOT / "datasets" / "handx_clip"  # data/handx_clip_embeddings.py
_TEXT_EMBEDDINGS = {}


def text_embeddings(directory):
    """One TextEmbeddings per directory, shared by the train and val datasets
    (HandX: 1.76 M embeddings, 3.6 GB)."""
    key = str(directory)
    if key not in _TEXT_EMBEDDINGS:
        _TEXT_EMBEDDINGS[key] = TextEmbeddings(directory)
    return _TEXT_EMBEDDINGS[key]


def _moments(tokens, weights=None):
    """Weighted mean / std of [N, 512] tokens."""
    tokens = tokens.double()
    w = torch.ones(len(tokens), dtype=torch.float64) if weights is None else torch.as_tensor(weights, dtype=torch.float64)
    mean = (w[:, None] * tokens).sum(0) / w.sum()
    var = (w[:, None] * (tokens - mean) ** 2).sum(0) / w.sum()
    return mean.float(), var.sqrt().float()


class _Generation:
    def _sample(self, x, texts, keyid):
        if self.is_training and self.drop_cond and np.random.binomial(1, self.drop_cond) == 1:
            texts = [""]  # unconditional
        tokens = torch.cat([self.text_encoder(t)["x"] for t in texts])
        return {
            "x": torch.as_tensor(np.asarray(x), dtype=torch.float32),
            "text": " ".join(texts),
            "tx": {"x": tokens, "length": len(tokens)},
            "tx_uncond": self.text_encoder(""),
            "keyid": keyid,
            "length": len(x),
            "dataset": self.name,
        }


class Bobsl198DGen(_Generation, Bobsl198D):
    def __init__(self, split, root=DEFAULT_ROOT, drop_cond=0.05, **kwargs):
        super().__init__(split, root=root, **kwargs)
        self.drop_cond = drop_cond
        annotations = TEST_ANNOTATIONS if split.startswith("test") else TRAIN_ANNOTATIONS
        self.text_encoder = text_embeddings(Path(root) / "annotations" / annotations)
        missing = [t for t in self.texts + [""] if t not in self.text_encoder]
        for t in missing:  # encoded once here, before the DataLoader workers fork
            self.text_encoder(t)
        if missing:
            print(f"{self.name} {split}: {len(missing)} texts without precomputed CLIP embedding, encoded now", flush=True)

    def __getitem__(self, index):
        begin, end = self.offsets[index], self.offsets[index + 1]
        j = begin + (np.random.randint(end - begin) if self.is_training else 0)
        with lmdb_env(self.lmdb_path).begin() as txn:
            record = pickle.loads(txn.get(self.segments[self.ann_segment[j]]))
        return self._sample(record["x"], [self.texts[self.ann_text[j]]], str(self.keyids[index]))

    def text_stats(self):
        """Over all the annotations of the split (HandMDM: one random annotation per keyid)."""
        tokens = torch.cat([self.text_encoder(t)["x"] for t in self.texts])
        mean, std = _moments(tokens, np.bincount(self.ann_text, minlength=len(self.texts)))
        return {"mean": mean, "std": std, "frames": len(self)}  # weight: tokens per epoch


class HandX198DGen(_Generation, HandX198D):
    FIELDS = ("left_texts", "right_texts", "interaction_texts")

    def __init__(self, split, clip_dir=DEFAULT_HANDX_CLIP, drop_cond=0.05, merged=False, **kwargs):
        super().__init__(split, **kwargs)
        self.drop_cond = drop_cond
        self.merged = merged
        self.text_encoder = text_embeddings(clip_dir)

    def _read(self, key):
        with lmdb_env(self.lmdb_path).begin() as txn:
            return pickle.loads(txn.get(key.encode()))

    def __getitem__(self, index):
        key = str(self.keys[index])
        record = self._read(key)
        j = np.random.randint(len(record["texts"])) if self.is_training else 0
        texts = [record["texts"][j]] if self.merged else [record[f][j] for f in self.FIELDS]
        return self._sample(np.asarray(record["x"])[: record["length"]], texts, key)

    def text_stats(self, n_clips=4096, seed=1234):
        """Over the 3 fields of every paraphrase of n_clips random clips (~60k tokens)."""
        keys = np.random.default_rng(seed).choice(self.keys, size=min(n_clips, len(self.keys)), replace=False)
        records = read_lmdb(self.lmdb_path, lambda txn: [pickle.loads(txn.get(str(k).encode())) for k in keys])
        tokens = torch.cat([self.text_encoder(t)["x"] for r in records for f in self.FIELDS for t in r[f]])
        mean, std = _moments(tokens)
        return {"mean": mean, "std": std, "frames": 3 * len(self)}  # weight: tokens per epoch
