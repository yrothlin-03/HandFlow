# Written for HandFlow (no upstream source): compares the train and test splits of our HandX
# LMDB (data/handx_preprocessor.py), after our 198D retrieval model matched HandX val clips
# well but HandX test clips at chance level. For N random clips of each split it prints:
#   - alignment: in MANO, wrist position = translation + a constant (the rest root joint), so
#     over a clip, wrist (joint_positions, from the file that also holds the texts) - transl
#     (x, from the MANO file) must stay constant up to the fit error (HandX: ~6 mm). A large
#     spread means motions and MANO parameters (hence texts and x) are not the same clip;
#   - the 198D features in units of the train std, per block (a shifted test would show here);
#   - lengths, paraphrases per clip, text lengths, examples, and test texts also seen in train.
#
#   python -m data.check_handx_splits --n 2000

import argparse
import pickle

import numpy as np

from data.retrieval_dataset import DEFAULT_HANDX, lmdb_env

BLOCKS = {"left transl": slice(0, 3), "left rot": slice(3, 99), "right transl": slice(99, 102), "right rot": slice(102, 198)}


def load(txn, keys):
    return [pickle.loads(txn.get(k.encode())) for k in keys]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(DEFAULT_HANDX))
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    with lmdb_env(args.root).begin() as txn:
        stats = pickle.loads(txn.get(b"__statistics__"))
        keys = {s: pickle.loads(txn.get(f"__keys__/{s}".encode())) for s in ("train", "test")}
        records = {s: load(txn, rng.choice(k, size=min(args.n, len(k)), replace=False)) for s, k in keys.items()}
    mean, std = np.asarray(stats["mean"]), np.asarray(stats["std"])
    train_texts = {r["texts"][0] for r in records["train"]}

    for split, recs in records.items():
        print(f"===== {split}: {len(keys[split])} clips, {len(recs)} read")
        # alignment wrist - transl, for both hand orders of joint_positions
        for name, (t_slice, hand) in {"left x / hand 0": (slice(0, 3), 0), "right x / hand 1": (slice(99, 102), 1),
                                      "left x / hand 1": (slice(0, 3), 1), "right x / hand 0": (slice(99, 102), 0)}.items():
            spread = [np.linalg.norm((np.asarray(r["joint_positions"])[:, hand, 0] - np.asarray(r["x"])[:, t_slice]).std(0))
                      for r in recs]
            print(f"  wrist - transl spread over a clip ({name}): median {1000 * np.median(spread):.1f} mm, "
                  f"p90 {1000 * np.percentile(spread, 90):.1f} mm")
        z = (np.concatenate([np.asarray(r["x"]) for r in recs]) - mean) / std
        for name, sl in BLOCKS.items():
            print(f"  {name:13s} in train-std units: mean {z[:, sl].mean(0).round(2)[:3]}..., "
                  f"|mean| {np.abs(z[:, sl].mean(0)).mean():.2f}, std {z[:, sl].std(0).mean():.2f}")
        lengths = np.array([r["length"] for r in recs])
        n_texts = np.array([len(r["texts"]) for r in recs])
        chars = np.array([len(r["texts"][0]) for r in recs])
        print(f"  length: {dict(zip(*np.unique(lengths, return_counts=True)))} | paraphrases: "
              f"{dict(zip(*np.unique(n_texts, return_counts=True)))} | text chars median {np.median(chars):.0f}")
        if split == "test":
            seen = np.mean([r["texts"][0] in train_texts for r in recs])
            print(f"  test texts[0] also among the {len(train_texts)} sampled train texts: {100 * seen:.1f}%")
        for r in recs[:2]:
            print(f"  example {r.get('id')}: {r['texts'][0][:220]}")


if __name__ == "__main__":
    main()
