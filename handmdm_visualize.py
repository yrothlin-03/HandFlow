# Look at the motions of the official HandMDM (274D), three panels side by side: the real motion,
# HandMDM as in the paper, HandMDM with the corrected sampling noise (docs/axis1.md §7, a bis).
#
# Reused as is: handmdm_eval.compute_features (THMR latents), handmdm_eval198.text_ranks,
#   data/bobsl_to_handx.py (SMPL-X 274D at 25 fps -> two MANO hands at 30 fps, mean hand shape),
#   handmdm_visualize198.print_stats and title_lines.
# Copied + modified: animate_panels, from Mano3DPlot.animate_feature_comparison (data/3d_mano_plot.py,
#   Yanic). Adaptation: any number of panels with their own titles, instead of exactly two.
#
# Nothing is generated here: the motions are those saved by handmdm_eval.py (inference_<seed>.pickle),
#   for both noises. Runs on CPU.
# Examples: --pick best / worst = ranked by THMR on the corrected motions (1 = right text first), one
#   example per text; random = fixed random clips. BOBSL signs last about half a second, so the GIFs
#   are played --slow times slower.
#
#   python handmdm_visualize.py --split test_seen --pick best worst random --n 5

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from data import Mano3DPlot
from data.bobsl3dt_loader import BOBSL3DT
from data.bobsl_to_handx import BobslToHandX
from data.motion_stats import FPS
from handmdm_eval import DEFAULT_THMR_DIR, PROJECT_ROOT, TextToEmb, chunks, compute_features, load_thmr
from handmdm_eval198 import text_ranks
from handmdm_inference import DEFAULT_RUN_DIR, build_diffusion
from handmdm_visualize198 import print_stats, title_lines

PANELS = {"real": "Real motion", "variance": "HandMDM (paper)", "std": "HandMDM, corrected noise"}


def parse_args():
    parser = argparse.ArgumentParser(description="GIFs of the official HandMDM: real | paper | corrected noise.")
    parser.add_argument("--split", choices=["test_seen", "test_unseen"], default="test_seen")
    parser.add_argument("--pick", nargs="+", choices=["best", "worst", "random"], default=["best", "worst", "random"])
    parser.add_argument("--n", type=int, default=5, help="number of GIFs per --pick, 0 = statistics only")
    parser.add_argument("--guidance", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--slow", type=float, default=3, help="slow motion factor of the GIFs")
    parser.add_argument("--dpi", type=int, default=80)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--thmr-dir", type=Path, default=DEFAULT_THMR_DIR)
    parser.add_argument("--dataset", default="bobsl3dt_test_manually_cleaned_phon_ms")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "datasets" / "HandMDM")
    return parser.parse_args()


def load_motions(args):
    """Texts, and for each panel the 274D motions and the rank THMR gives to the right text."""
    dataset = BOBSL3DT(args.dataset, args.split, root=args.data_root)
    ckpt = torch.load(args.run_dir / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False)
    diffusion = build_diffusion(args.run_dir, ckpt["state_dict"])  # only its motion statistics are used
    thmr, thmr_cfg, _ = load_thmr(args.thmr_dir, "last", device="cpu")
    text_model = TextToEmb(thmr_cfg["data"]["text_to_token_emb"]["modelname"], device="cpu")

    motions = {"real": [dataset.load_keyid(k)["x"].numpy() for k in dataset.keyids]}
    ranks = {}
    for noise, suffix in (("variance", ""), ("std", "_std")):
        path = (args.run_dir / "metrics" / args.dataset / args.split
                / f"guidance{args.guidance}_epoch{ckpt['epoch']}{suffix}" / f"inference_{args.seed}.pickle")
        if not path.is_file():
            raise SystemExit(f"Missing {path}: run handmdm_eval.py --noise {noise} first")
        with open(path, "rb") as f:
            motions[noise], keyids = pickle.load(f), pickle.load(f)
        if keyids != dataset.keyids:  # compute_features would generate again, and overwrite the file
            raise SystemExit(f"{path} was generated for other clips")
        result = compute_features(diffusion, thmr, text_model, dataset, args.guidance, 128, inference_path=path)
        ranks[noise] = text_ranks(result)
    ranks["real"] = text_ranks({**result, "gen_latents": result["gt_latents"]})
    print(f"{len(dataset)} clips, {len(result['unique_texts'])} texts | right text ranked first: "
          + ", ".join(f"{PANELS[name]} {100 * np.mean(ranks[name] == 1):.1f}%" for name in PANELS))
    return dataset.keyids, result["texts"], motions, ranks


def to_198(converter, motions, batch_size=64):
    return [out["x"] for idx in chunks(len(motions), batch_size)
            for out in converter.convert_batch([motions[i] for i in idx])]


def pick_examples(texts, ranks, n, how):
    # fixed orders; another one for random, else it shows the "best" again (half the clips are ranked 1)
    order = np.random.default_rng(1 if how == "random" else 0).permutation(len(texts))
    if how != "random":
        order = order[np.argsort(ranks[order] if how == "best" else -ranks[order], kind="stable")]
    chosen = {}
    for i in order:
        chosen.setdefault(texts[i], int(i))  # one example per text
    return list(chosen.values())[:n]


def animate_panels(plot, panels, mesh_alpha=0.85):
    """panels: {title: [T, 198] motion}, all of the same length, drawn in the same space."""
    betas = np.zeros(10)
    decoded = [(name, plot.decode_features(x, betas, betas)) for name, x in panels.items()]
    frame_count = len(decoded[0][1]["left_vertices"])
    if any(len(values["left_vertices"]) != frame_count for _, values in decoded):
        raise ValueError("all panels must have the same length")
    figure, axes = plt.subplots(1, len(decoded), figsize=(len(decoded) * plot.figsize[0], plot.figsize[1]),
                                subplot_kw={"projection": "3d"})
    points = np.concatenate([values[f"{side}_vertices"].reshape(-1, 3)
                             for _, values in decoded for side in ("left", "right")])
    artists = []
    for axis, (name, values) in zip(axes, decoded):
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_zlabel("z")
        axis.view_init(elev=20, azim=-60)
        plot._set_equal_limits(axis, points)
        for side, color in (("left", plot.left_color), ("right", plot.right_color)):
            vertices, faces = values[f"{side}_vertices"], values[f"{side}_faces"]
            collection = Poly3DCollection(vertices[0][faces], facecolor=color, edgecolor="none", alpha=mesh_alpha)
            axis.add_collection3d(collection)
            artists.append((axis, name, collection, vertices, faces))

    def update(frame):
        for axis, name, collection, vertices, faces in artists:
            axis.set_title(f"{name}\nframe {frame + 1}/{frame_count}", fontsize=10)
            collection.set_verts(vertices[frame][faces])
        return [artist[2] for artist in artists]

    update(0)
    return figure, FuncAnimation(figure, update, frames=frame_count, interval=1000 / plot.fps, blit=False)


def main():
    args = parse_args()
    keyids, texts, motions, ranks = load_motions(args)
    converter = BobslToHandX()
    motions = {name: to_198(converter, m) for name, m in motions.items()}
    for noise in ("variance", "std"):
        print(f"\n== {PANELS[noise]}")
        print_stats({"real": motions["real"], "generated": motions[noise], "length": [len(x) for x in motions["real"]]})
    if not args.n:
        return

    out_dir = args.run_dir / "metrics" / args.dataset / args.split / f"gifs_guidance{args.guidance}_seed{args.seed}"
    plot = Mano3DPlot(fps=FPS / args.slow, figsize=(5, 5))
    for how in args.pick:
        for i in pick_examples(texts, ranks["std"], args.n, how):
            figure, animation = animate_panels(
                plot, {f"{title} | right text ranked {ranks[name][i]}": motions[name][i] for name, title in PANELS.items()})
            lines = title_lines(texts[i], f"{args.split} {keyids[i]} | {how} | played {args.slow:g}x slower")
            figure.set_size_inches(15, 5 + 0.15 * len(lines))
            figure.suptitle("\n".join(lines), fontsize=8, x=0.01, ha="left")
            figure.tight_layout(rect=(0, 0, 1, 1 - 0.15 * len(lines) / figure.get_figheight()))
            print(plot.save_gif(animation, out_dir / f"{how}_{keyids[i].replace('/', '_')}.gif", dpi=args.dpi), flush=True)
            plt.close(figure)


if __name__ == "__main__":
    main()
