# Written for HandFlow (no upstream source): converts all of BOBSL3DT to the HandX 198D
# format (30 fps) with data/bobsl_to_handx.py, in shards that run in parallel (job array),
# then merges them into one LMDB. Design: docs/axis1.md §3.
#
#   python -m data.convert_bobsl3dt convert --shard 0 --num-shards 32   (one per array task)
#   python -m data.convert_bobsl3dt merge --num-shards 32               (once, at the end)
#   python -m data.convert_bobsl3dt convert --limit 500                 (speed test)
#   python -m data.convert_bobsl3dt check                               (reads the result back)
#
# A "segment" is one (episode, start, end) extract; the key is the same string, so that a
# loader finds the motion of any annotation from its path/start/end. Segments shared by
# several annotations are converted once.
#
# Output (<out> = datasets/bobsl3dt_198d):
#   shards/shard_XXX/       one LMDB per array task (deleted by hand after the merge)
#   lmdb/                   the merged LMDB: segment key -> pickle {"x" [T, 198] float16,
#                           "length"}, plus "__metadata__" and "__statistics__" (mean/std
#                           of the 198 features over the train frames, float64 sums)
#   splits/*.txt            train, val (= all - train, missing from the release),
#                           test_seen, test_unseen: annotation keyids, as in HandMDM
#   failed_shard_XXX.txt    segments that could not be converted (missing frames...)
import argparse
import json
import pickle
import time
from pathlib import Path

import lmdb
import numpy as np

from data.bobsl3dt_loader import DEFAULT_ROOT, LmdbMotionLoader, read_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PROJECT_ROOT / "datasets" / "bobsl3dt_198d"
TRAIN_ANNOTATIONS = "bobsl3dt"
TEST_ANNOTATIONS = "bobsl3dt_test_manually_cleaned_phon_ms"
MAP_SIZE = 1 << 40  # LMDB maximum size (1 TB of address space, not disk)


def segment_key(path, start, end):
    return f"{Path(path).stem}/{start:.3f}-{end:.3f}"


def load_annotations(name, root=DEFAULT_ROOT):
    with open(Path(root) / "annotations" / name / "annotations.json") as f:
        return json.load(f)


def all_segments(root=DEFAULT_ROOT):
    """Unique segments of the train/val annotations and of the test annotations."""
    segments = {}
    for name in (TRAIN_ANNOTATIONS, TEST_ANNOTATIONS):
        for entry in load_annotations(name, root).values():
            for a in entry["annotations"]:
                segments[segment_key(entry["path"], a["start"], a["end"])] = (entry["path"], a["start"], a["end"])
    return [segments[k] + (k,) for k in sorted(segments)]


def convert(args):
    from data.bobsl_to_handx import BobslToHandX

    segments = all_segments(args.root)[args.shard::args.num_shards]
    if args.limit:
        segments = segments[:args.limit]
    print(f"shard {args.shard}/{args.num_shards}: {len(segments)} segments", flush=True)

    converter = BobslToHandX()
    loader = LmdbMotionLoader(Path(args.root) / "motions" / "lmdb--bobsl3dt")
    path = args.out / "shards" / f"shard_{args.shard:03d}"
    path.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(path), map_size=MAP_SIZE)
    failed, done, t0 = [], 0, time.time()

    for begin in range(0, len(segments), args.batch_size):
        batch, motions = [], []
        for episode, start, end, key in segments[begin:begin + args.batch_size]:
            motion = loader(episode, start, end)
            expected = int(end * loader.fps) - int(start * loader.fps)
            # the loader stops silently at the first missing frame: keep complete clips only
            if motion["length"] == 0 or motion["length"] != expected:
                failed.append(f"{key}\t{motion['length']}/{expected} frames")
                continue
            batch.append(key)
            motions.append(motion["x"].numpy())
        outputs = converter.convert_batch(motions) if motions else []
        with env.begin(write=True) as txn:
            for key, out in zip(batch, outputs):
                record = {"x": out["x"].astype(np.float16), "length": out["length"]}
                txn.put(key.encode(), pickle.dumps(record, protocol=pickle.HIGHEST_PROTOCOL))
        done += len(batch)
        if (begin // args.batch_size) % 50 == 0:
            seen = min(begin + args.batch_size, len(segments))
            print(f"  {seen}/{len(segments)} | {seen / (time.time() - t0):.1f} segments/s", flush=True)

    env.close()
    (args.out / f"failed_shard_{args.shard:03d}.txt").write_text("\n".join(failed) + ("\n" if failed else ""))
    print(f"done: {done} converted, {len(failed)} failed, {time.time() - t0:.0f} s", flush=True)


def write_splits(root, out):
    """Annotation keyids per split. val.txt is not in the release: val = all - train."""
    splits_dir = Path(out) / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_dir = Path(root) / "annotations" / TRAIN_ANNOTATIONS
    test_dir = Path(root) / "annotations" / TEST_ANNOTATIONS
    train = read_split(train_dir, "train")
    train_set = set(train)
    splits = {
        "train": train,
        "val": [k for k in read_split(train_dir, "all") if k not in train_set],
        "test_seen": read_split(test_dir, "test_seen"),
        "test_unseen": read_split(test_dir, "test_unseen"),
    }
    for name, keyids in splits.items():
        (splits_dir / f"{name}.txt").write_text("\n".join(keyids) + "\n")
        print(f"  splits/{name}.txt: {len(keyids)} keyids")
    return splits


def merge(args):
    splits = write_splits(args.root, args.out)
    annotations = load_annotations(TRAIN_ANNOTATIONS, args.root)
    train_keys = {segment_key(annotations[k]["path"], a["start"], a["end"])
                  for k in splits["train"] if k in annotations for a in annotations[k]["annotations"]}

    path = args.out / "lmdb"
    path.mkdir(parents=True, exist_ok=True)
    out_env = lmdb.open(str(path), map_size=MAP_SIZE)
    total, frames, sums, squares, count = 0, 0, np.zeros(198), np.zeros(198), 0
    for shard in range(args.num_shards):
        shard_path = args.out / "shards" / f"shard_{shard:03d}"
        assert shard_path.exists(), f"missing {shard_path}: did every array task finish?"
        env = lmdb.open(str(shard_path), readonly=True, lock=False)
        with env.begin() as txn, out_env.begin(write=True) as out_txn:
            for key, value in txn.cursor():
                out_txn.put(key, value)
                record = pickle.loads(value)
                total += 1
                frames += record["length"]
                if key.decode() in train_keys:
                    x = record["x"].astype(np.float64)
                    sums += x.sum(0)
                    squares += (x ** 2).sum(0)
                    count += len(x)
        env.close()
        print(f"  shard {shard}: {total} segments so far", flush=True)

    mean = sums / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 0))
    with out_env.begin(write=True) as txn:
        txn.put(b"__metadata__", pickle.dumps({
            "fps": 30, "dimension": 198, "dtype": "float16", "source": "BOBSL3DT (lmdb--bobsl3dt)",
            "conversion": "data/bobsl_to_handx.py", "segments": total, "frames": int(frames),
            "key": "<episode>/<start:.3f>-<end:.3f> (seconds, as in annotations.json)",
        }))
        txn.put(b"__statistics__", pickle.dumps({"mean": mean.astype(np.float32),
                                                 "std": std.astype(np.float32), "frames": count}))
    out_env.close()
    failed = sum(len(p.read_text().splitlines()) for p in args.out.glob("failed_shard_*.txt"))
    print(f"merged: {total} segments, {frames} frames, {failed} failed | train stats on {count} frames")


def check(args):
    """Reads the merged LMDB back: every split annotation finds its segment, no NaN/inf,
    lengths consistent. To run once before deleting shards/."""
    failed = {}
    for p in sorted(args.out.glob("failed_shard_*.txt")):
        for line in p.read_text().splitlines():
            key, info = line.split("\t")
            failed[key] = info
    env = lmdb.open(str(args.out / "lmdb"), readonly=True, lock=False)
    with env.begin() as txn:
        meta = pickle.loads(txn.get(b"__metadata__"))
        stats = pickle.loads(txn.get(b"__statistics__"))
        print(f"entries: {txn.stat()['entries'] - 2} (metadata: {meta['segments']} segments, {meta['frames']} frames)")
        print(f"train std: min {stats['std'].min():.4f}, max {stats['std'].max():.4f} | "
              f"translation std (m): {stats['std'][[0, 1, 2, 99, 100, 101]].round(3)}")

        # annotations.json takes several GB once in Python: one file in memory at a time
        for name, splits in [(TRAIN_ANNOTATIONS, ["train", "val"]),
                             (TEST_ANNOTATIONS, ["test_seen", "test_unseen"])]:
            annotations = load_annotations(name, args.root)
            for split in splits:
                keyids = (args.out / "splits" / f"{split}.txt").read_text().split()
                n, missing, first_missing = 0, [], 0
                for k in keyids:
                    for i, a in enumerate(annotations[k]["annotations"]):
                        key = segment_key(annotations[k]["path"], a["start"], a["end"])
                        n += 1
                        if txn.get(key.encode()) is None:
                            missing.append(key)
                            first_missing += i == 0  # annotation 0 is the one used at test time
                print(f"{split}: {len(keyids)} keyids, {n} annotations, {len(missing)} missing "
                      f"({first_missing} of them annotation 0, the one used in eval) {sorted(set(missing))[:4]}")
            del annotations

        lengths, bad = [], []
        for key, value in txn.cursor():
            if key.startswith(b"__"):
                continue
            record = pickle.loads(value)
            x = record["x"]
            lengths.append(record["length"])
            if x.shape != (record["length"], 198) or not np.isfinite(x).all():
                bad.append(key.decode())
    env.close()
    lengths = np.array(lengths)
    print(f"bad records (shape or NaN/inf): {len(bad)} {bad[:4]}")
    print(f"length (frames at 30 fps): min {lengths.min()}, median {np.median(lengths):.0f}, "
          f"p95 {np.percentile(lengths, 95):.0f}, max {lengths.max()} | "
          f"<= 60 frames (2 s, HandX length): {100 * (lengths <= 60).mean():.1f}%")
    print(f"failed segments: {failed}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["convert", "merge", "check"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64, help="segments per SMPL-X pass")
    parser.add_argument("--limit", type=int, default=0, help="convert only the first N segments")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    {"convert": convert, "merge": merge, "check": check}[args.step](args)


if __name__ == "__main__":
    main()
