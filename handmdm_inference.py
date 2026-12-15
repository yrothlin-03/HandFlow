# Source: https://github.com/leorebensabath/HandMDM/blob/main/inference.py
#
# Adaptations:
#   - The model is built directly from our port (models/handmdm/) with the hyperparameters
#     read from the run's config.json, instead of hydra.instantiate on HandMDM's classes:
#     we do not use Hydra, Lightning or STMC. The weights load with strict=True.
#   - Text is encoded with our CLIP_wrapper + to_tx_dict instead of HandMDM's
#     TextEmbeddings + collate helpers (same CLIP ViT-B/32 vector, same "tx" dict).
#   - Several texts are generated in one batch (HandMDM: one text per call), so the same
#     script can later be run on the HandX test texts.
#   - Outputs are saved in one .npz (motions [N, T, 274] + texts) instead of one .npy per text.
#   - The SMPL-X video rendering (render=True) is not ported yet: it needs the SMPL-X body
#     model; it will come with the SMPL-X -> MANO conversion and visualization step.
# Unchanged defaults: guidance 15, length 15 frames (25 fps), seed 1234, null text "".

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from models.handmdm import (
    CLIP_wrapper,
    CosineBetaSchedule,
    GaussianDiffusion,
    Normalizer,
    TransformerDenoiser,
    to_tx_dict,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_RUN_DIR = PROJECT_ROOT / "checkpoints" / "handmdm" / "mdm_bobsl3dt_phonology_hms"
DEFAULT_TEXT = (
    "The right hand, shaped as a fist with the thumb extended upwards, is positioned "
    "so the thumb tip touches the chin. The palm faces sideways"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate motions with the official HandMDM checkpoint.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR,
                        help="folder with config.json and checkpoints/<ckpt>.ckpt")
    parser.add_argument("--ckpt", default="last", help="checkpoint name inside run-dir/checkpoints")
    parser.add_argument("--texts", nargs="+", default=[DEFAULT_TEXT], help="one or more descriptions")
    parser.add_argument("--texts-file", type=Path, default=None, help="text file, one description per line")
    parser.add_argument("--length", type=int, default=15, help="motion length in frames (25 fps)")
    parser.add_argument("--guidance", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=None,
                        help="output .npz (default: <run-dir>/inference/generated.npz)")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_diffusion(run_dir, state_dict):
    cfg = json.loads((run_dir / "config.json").read_text())["diffusion"]

    denoiser_cfg = {k: v for k, v in cfg["denoiser"].items() if k != "_target_"}
    denoiser = TransformerDenoiser(**denoiser_cfg)
    schedule = CosineBetaSchedule(s=cfg["schedule"]["s"])

    # Placeholder statistics with the right shapes: the real values come from the checkpoint
    motion_dim = state_dict["motion_normalizer.mean"].shape
    text_dim = state_dict["text_normalizer.mean"].shape
    motion_normalizer = Normalizer(mean=torch.zeros(motion_dim), std=torch.ones(motion_dim))
    text_normalizer = Normalizer(mean=torch.zeros(text_dim), std=torch.ones(text_dim))

    diffusion = GaussianDiffusion(
        denoiser=denoiser,
        schedule=schedule,
        timesteps=cfg["timesteps"],
        motion_normalizer=motion_normalizer,
        text_normalizer=text_normalizer,
        prediction=cfg["prediction"],
    )
    diffusion.load_state_dict(state_dict, strict=True)
    return diffusion.eval()


@torch.inference_mode()
def generate(diffusion, text_encoder, texts, length, guidance, device):
    tx_emb = to_tx_dict(text_encoder(texts, device=device))
    # null condition for classifier-free guidance: embedding of the empty text
    uncond = text_encoder([""], device=device).expand(len(texts), -1)
    tx_emb_uncond = to_tx_dict(uncond)

    infos = {
        "all_lengths": torch.full((len(texts),), length, device=device),
        "all_texts": texts,
        "guidance_weight": guidance,
    }
    motions = diffusion(tx_emb, tx_emb_uncond, infos, progress_bar=None)
    return motions.cpu().numpy()


def main():
    args = parse_args()
    texts = args.texts
    if args.texts_file is not None:
        texts = [line.strip() for line in args.texts_file.read_text().splitlines() if line.strip()]

    ckpt_path = args.run_dir / "checkpoints" / f"{args.ckpt}.ckpt"
    print(f"Loading {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    set_seed(args.seed)
    diffusion = build_diffusion(args.run_dir, ckpt["state_dict"]).to(args.device)
    text_encoder = CLIP_wrapper("ViT-B/32", device=args.device)

    print(f"Generating {len(texts)} motion(s) of {args.length} frames, guidance {args.guidance}")
    motions = generate(diffusion, text_encoder, texts, args.length, args.guidance, args.device)

    output = args.output or args.run_dir / "inference" / "generated.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, motions=motions, texts=np.array(texts), length=args.length,
             guidance=args.guidance, seed=args.seed)
    print(f"Saved motions {motions.shape} to {output}")


if __name__ == "__main__":
    main()
