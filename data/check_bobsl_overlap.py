# Data leakage check on BOBSL3DT: are val / test clips also in the train split?
# Written for HandFlow (no upstream source). Reads the annotations only, no motion.
#
# Two keyids can point to the same extract of a video, so comparing keyids is not enough. For each
# clip of val, test_seen and test_unseen, we look for train clips of the same episode:
#   - same keyid;
#   - same extract (same episode, start and end);
#   - overlap >= 50% of the clip, or any overlap at all.
# Splits: those of the release; val = all - train (our reconstruction, data/convert_bobsl3dt.py).
#
# About 5 GB of annotations in memory: run it on the CPU partition, not on gpu-gw.
#   python -m data.check_bobsl_overlap

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from data.bobsl3dt_loader import DEFAULT_ROOT, read_split
from data.convert_bobsl3dt import TEST_ANNOTATIONS, TRAIN_ANNOTATIONS, load_annotations


def extracts(annotations, keyids):
    """(keyid, episode, start, end) of each keyid: its annotations all share one extract."""
    out = []
    for keyid in keyids:
        if keyid in annotations:
            a = annotations[keyid]["annotations"][0]
            out.append((keyid, Path(annotations[keyid]["path"]).stem, a["start"], a["end"]))
    return out


def report(name, clips, train_keyids, train_by_episode):
    same_keyid = same_extract = half = some = shared_episode = 0
    for keyid, episode, start, end in clips:
        same_keyid += keyid in train_keyids
        train = train_by_episode.get(episode)
        if train is None:
            continue
        shared_episode += 1
        overlap = np.minimum(train[:, 1], end) - np.maximum(train[:, 0], start)
        same_extract += bool((np.abs(train - [start, end]).max(1) < 1e-3).any())
        half += bool(overlap.max() >= 0.5 * (end - start))
        some += bool(overlap.max() > 0)
    n = len(clips)
    print(f"{name:12s} {n:>7d} clips, {len({c[1] for c in clips})} episodes | " + " | ".join(
        f"{label} {k} ({100 * k / max(n, 1):.1f}%)" for label, k in [
            ("in an episode of train", shared_episode), ("same keyid", same_keyid), ("same extract", same_extract),
            ("overlap >= 50%", half), ("any overlap", some)]), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Overlap between the BOBSL3DT train clips and val / test.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()

    folder = args.root / "annotations"
    annotations = load_annotations(TRAIN_ANNOTATIONS, args.root)
    train_keyids = set(read_split(folder / TRAIN_ANNOTATIONS, "train"))
    val_keyids = [k for k in read_split(folder / TRAIN_ANNOTATIONS, "all") if k not in train_keyids]
    train_by_episode = defaultdict(list)
    for _, episode, start, end in extracts(annotations, train_keyids):
        train_by_episode[episode].append((start, end))
    train_by_episode = {episode: np.array(v) for episode, v in train_by_episode.items()}
    print(f"train        {len(train_keyids):>7d} clips, {len(train_by_episode)} episodes")
    report("val", extracts(annotations, val_keyids), train_keyids, train_by_episode)
    del annotations

    annotations = load_annotations(TEST_ANNOTATIONS, args.root)
    for split in ("test_seen", "test_unseen"):
        clips = extracts(annotations, read_split(folder / TEST_ANNOTATIONS, split))
        report(split, clips, train_keyids, train_by_episode)


if __name__ == "__main__":
    main()
