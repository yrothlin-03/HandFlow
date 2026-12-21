# Written for HandFlow (no upstream source): measures how similar the texts of a dataset are
# for the MPNet sentence embeddings that TMR uses to filter wrong negatives.
# TMR's two thresholds (models/thmr/losses.py, metrics.py):
#   - training: a negative is removed from the contrastive loss if its text has a cosine
#     similarity > 2 * 0.80 - 1 = 0.60 with the sample's text;
#   - validation metrics: texts with cosine >= 0.95 count as the right answer.
# They were set for short, varied sentences (HumanML3D). With long, templated texts (HandX:
# "Left hand: ... Right hand: ... Interaction: ..."), most pairs may pass them: the loss would
# then have almost no negatives, and the val R@k would count many texts as correct.
#
#   python -m data.check_text_similarity --n 2000

import argparse
import pickle

import numpy as np
import torch

from data.convert_bobsl3dt import TRAIN_ANNOTATIONS, load_annotations
from data.retrieval_dataset import DEFAULT_HANDX, lmdb_env
from models.thmr import TextToEmb


def report(name, texts, model, batch_size):
    emb = torch.cat([model(texts[i:i + batch_size]) for i in range(0, len(texts), batch_size)]).cpu().numpy()
    sims = emb @ emb.T
    pairs = sims[np.triu_indices(len(texts), k=1)]
    identical = np.array([a == b for a, b in zip(texts[::2], texts[1::2])]).mean()
    print(f"===== {name}: {len(texts)} texts (one per random sample), {len(set(texts))} distinct")
    print(f"  cosine between two texts: median {np.median(pairs):.2f}, p10 {np.percentile(pairs, 10):.2f}, "
          f"p90 {np.percentile(pairs, 90):.2f}, p99 {np.percentile(pairs, 99):.2f}")
    print(f"  pairs > 0.60 (removed from the training loss): {100 * (pairs > 0.60).mean():.1f}% "
          f"-> in a batch of 32, {31 * (pairs > 0.60).mean():.1f} of the 31 negatives removed on average")
    print(f"  pairs >= 0.95 (count as correct in the val metrics): {100 * (pairs >= 0.95).mean():.2f}% "
          f"-> among 2048 val texts, {2047 * (pairs >= 0.95).mean():.0f} 'correct' texts per motion on average")
    print(f"  identical texts for two random samples: {100 * identical:.2f}%")
    for t in texts[:2]:
        print(f"  example: {t[:160]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--handx-root", default=str(DEFAULT_HANDX))
    parser.add_argument("--sent-model", default="sentence-transformers/all-mpnet-base-v2")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-bobsl", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    model = TextToEmb(args.sent_model, mean_pooling=True, device=args.device)

    with lmdb_env(args.handx_root).begin() as txn:
        keys = pickle.loads(txn.get(b"__keys__/train"))
        records = [pickle.loads(txn.get(k.encode())) for k in rng.choice(keys, size=args.n, replace=False)]
    report("HandX train (paraphrase 0)", [r["texts"][0] for r in records], model, args.batch_size)

    if not args.skip_bobsl:  # the annotations take several GB in memory
        annotations = load_annotations(TRAIN_ANNOTATIONS)
        keyids = rng.choice(list(annotations), size=args.n, replace=False)
        texts = [annotations[k]["annotations"][rng.integers(len(annotations[k]["annotations"]))]["text"] for k in keyids]
        del annotations
        report("BOBSL3DT train (random annotation)", texts, model, args.batch_size)


if __name__ == "__main__":
    main()
