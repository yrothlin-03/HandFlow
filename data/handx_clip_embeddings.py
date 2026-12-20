# Precomputes the CLIP embeddings of the HandX texts, in the HandMDM format, so that
# HandMDM can be conditioned on HandX (step 5 of axis 1, docs/axis1.md).
#   python -m data.handx_clip_embeddings [--device cuda]
#
# Source: save_text_embeddings in
#   https://github.com/leorebensabath/HandMDM/blob/main/src/data/text.py
# Adaptations:
#   - texts are read from our HandX LMDB (data/handx_loader.py) instead of annotations.json;
#   - we encode, for every sequence and paraphrase, the combined text (our preprocessor's
#     "Left hand: ... Right hand: ... Interaction: ...") AND the three fields alone, so that
#     the text format can be chosen later without recomputing (docs/axis1.md §4);
#   - texts are sorted instead of list(set(...)) (same content, reproducible order);
#   - token-length statistics are printed: CLIP reads at most 77 tokens and HandMDM's
#     CLIP_wrapper truncates silently (truncate=True).
# Output format (identical to HandMDM, read by data/bobsl3dt_loader.TextEmbeddings):
#   <out>/text_embeddings/ViT-B/32.npy        [N, 512] float32, one row per unique text
#   <out>/text_embeddings/ViT-B/32_slice.npy  [N, 2] (begin, end) rows of each text
#   <out>/text_embeddings/ViT-B/32_index.json {text: i}
import argparse
import json
import pickle
from pathlib import Path

import lmdb
import numpy as np
import torch
from tqdm import tqdm

from data.handx_loader import load_config, read_database_header, resolve_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLIP_CONTEXT = 77  # CLIP text encoder: 77 tokens including start and end tokens


def read_handx_texts(root, splits=("train", "test")):
    """All the texts of the HandX LMDB: combined texts and the three fields, per split."""
    texts = {split: {"combined": set(), "left": set(), "right": set(), "interaction": set()}
             for split in splits}
    # headers first: lmdb refuses to open the same environment twice in one process
    split_keys = {split: read_database_header(root, split)[2] for split in splits}
    env = lmdb.open(str(root), subdir=True, readonly=True, lock=False, readahead=False)
    for split, keys in split_keys.items():
        with env.begin(buffers=False) as txn:
            for key in tqdm(keys, desc=f"read {split}"):
                record = pickle.loads(txn.get(key.encode("utf-8")))
                texts[split]["combined"].update(record["texts"])
                texts[split]["left"].update(record["left_texts"])
                texts[split]["right"].update(record["right_texts"])
                texts[split]["interaction"].update(record["interaction_texts"])
    env.close()
    return texts


def token_lengths(texts):
    from clip.simple_tokenizer import SimpleTokenizer
    tokenizer = SimpleTokenizer()
    return np.array([len(tokenizer.encode(t)) + 2 for t in texts])


def print_token_stats(name, texts):
    lengths = token_lengths(sorted(texts))
    print(f"    {name:<18} {len(lengths):>7} texts | tokens median {np.median(lengths):.0f}, "
          f"p95 {np.percentile(lengths, 95):.0f}, max {lengths.max()} | "
          f"> {CLIP_CONTEXT} (truncated): {100 * (lengths > CLIP_CONTEXT).mean():.1f}%")


def save_text_embeddings(texts, out_dir, encoder, modelname="ViT-B/32", batch_size=1024):
    """HandMDM format: one 512D row per unique text, with its (begin, end) slice."""
    all_texts = sorted(set(texts) | {""})
    rows = []
    for start in tqdm(range(0, len(all_texts), batch_size), desc="CLIP"):
        rows.append(encoder(all_texts[start:start + batch_size]).cpu().numpy().astype(np.float32))
    big = np.concatenate(rows)
    index = np.stack([np.arange(len(big)), np.arange(len(big)) + 1], axis=1)

    path = Path(out_dir) / "text_embeddings" / f"{modelname}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, big)
    np.save(path.with_name(f"{path.stem}_slice.npy"), index)
    with open(path.with_name(f"{path.stem}_index.json"), "w") as f:
        json.dump({t: i for i, t in enumerate(all_texts)}, f)
    print(f"{len(big)} embeddings {big.shape} written in {path.parent}")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=None, help="default: configs/data/handx.yaml")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "datasets" / "handx_clip")
    parser.add_argument("--bobsl-index", type=Path,
                        default=PROJECT_ROOT / "datasets" / "HandMDM" / "annotations" / "bobsl3dt"
                        / "text_embeddings" / "ViT-B" / "32_index.json",
                        help="BOBSL3DT texts, only for the token statistics")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--stats-only", action="store_true")
    args = parser.parse_args()

    root = args.root or resolve_path(load_config()["paths"]["output"])
    texts = read_handx_texts(root)

    print("CLIP token lengths:")
    for split in texts:
        for field, values in texts[split].items():
            print_token_stats(f"{split}/{field}", values)
    if args.bobsl_index.exists():
        with open(args.bobsl_index) as f:
            print_token_stats("BOBSL3DT", [t for t in json.load(f) if t])
    if args.stats_only:
        return

    from models.handmdm import CLIP_wrapper
    encoder = CLIP_wrapper("ViT-B/32", device=args.device)
    everything = set().union(*(v for split in texts.values() for v in split.values()))
    save_text_embeddings(everything, args.out, encoder)


if __name__ == "__main__":
    main()
