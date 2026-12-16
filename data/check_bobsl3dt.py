# Written for HandFlow (no upstream source): checks that a BOBSL3DT split is complete
# on disk, i.e. that the evaluation sees every example the authors saw.
#   python data/check_bobsl3dt.py [--dataset ...] [--split ...]
import argparse
import json
from pathlib import Path

import numpy as np

from data.bobsl3dt_loader import DEFAULT_ROOT, LmdbMotionLoader, read_split

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="bobsl3dt_test_manually_cleaned_phon_ms")
parser.add_argument("--split", default="test_unseen")
parser.add_argument("--root", default=str(DEFAULT_ROOT))
parser.add_argument("--lmdb-name", default="lmdb--bobsl3dt")
args = parser.parse_args()

root = Path(args.root)
ann_dir = root / "annotations" / args.dataset

# 1. Split file vs annotations
split_ids = read_split(ann_dir, args.split)
annotations = json.load(open(ann_dir / "annotations.json"))
kept = [k for k in split_ids if k in annotations]
print(f"[1] split file: {len(split_ids)} ids | in annotations.json: {len(kept)} "
      f"| missing: {len(split_ids) - len(kept)}")

# 2. Every example's motion: frames read from the LMDB vs frames expected
#    (the loader stops silently at the first missing frame, so a truncated
#    clip would not raise an error)
loader = LmdbMotionLoader(root / "motions" / args.lmdb_name)
incomplete = []
for k in kept:
    a = annotations[k]["annotations"][0]
    expected = int(a["end"] * loader.fps) - int(a["start"] * loader.fps)
    motion = loader(annotations[k]["path"], a["start"], a["end"])
    if motion["length"] != expected or not np.isfinite(motion["x"].numpy()).all():
        incomplete.append((k, motion["length"], expected))
print(f"[2] motions complete: {len(kept) - len(incomplete)}/{len(kept)}")
for k, got, exp in incomplete[:10]:
    print(f"    {k}: {got}/{exp} frames")

# 3. Files of the annotation folder (text_embeddings/ViT-B/32.npy is the known gap)
print("[3] files in", ann_dir)
for f in sorted(ann_dir.rglob("*")):
    if f.is_file():
        print(f"    {f.relative_to(ann_dir)}  {f.stat().st_size / 1e6:.2f} MB")
