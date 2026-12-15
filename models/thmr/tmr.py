# Source:
#   get_sim_matrix, TMR:  https://github.com/leorebensabath/HandMDM/blob/main/TMR/src/model/tmr.py
#   encode (from TEMOS):  https://github.com/leorebensabath/HandMDM/blob/main/TMR/src/model/temos.py
#   load_thmr:            https://github.com/leorebensabath/HandMDM/blob/main/TMR/src/load.py
#   collate_x_dict:       https://github.com/leorebensabath/HandMDM/blob/main/TMR/src/data/collate.py
#
# Adaptations:
#   - TMR keeps only what evaluation needs: the two encoders and encode() (verbatim logic,
#     VAE latent = mean when sample_mean=True). The decoder, the losses (reconstruction, KL,
#     InfoNCE) and the Lightning training/validation steps are not ported yet; they will be
#     needed when we train the common 198D retrieval model.
#   - load_thmr builds the encoders from the run's config.json and loads their weights
#     directly from the Lightning checkpoint (motion_encoder.* / text_encoder.* keys),
#     strict per module. The original first split the checkpoint into "<ckpt>_weights/*.pt"
#     files on disk (extract_ckpt) and used Hydra; the loaded weights are the same.
#   - get_sim_matrix, collate_x_dict, length_to_mask: verbatim.

import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .actor import ACTORStyleEncoder


# x.T will be deprecated in pytorch
def transpose(x):
    return x.permute(*torch.arange(x.ndim - 1, -1, -1))


def get_sim_matrix(x, y):
    # cosine similarity between every pair of latents
    x_logits = torch.nn.functional.normalize(x, dim=-1)
    y_logits = torch.nn.functional.normalize(y, dim=-1)
    return x_logits @ transpose(y_logits)


def length_to_mask(length, device: torch.device = None) -> Tensor:
    if device is None:
        device = "cpu"
    if isinstance(length, list):
        length = torch.tensor(length, device=device)
    max_len = max(length)
    return torch.arange(max_len, device=device).expand(len(length), max_len) < length.unsqueeze(1)


def collate_tensor_with_padding(batch: List[Tensor]) -> Tensor:
    dims = batch[0].dim()
    max_size = [max([b.size(i) for b in batch]) for i in range(dims)]
    canvas = batch[0].new_zeros(size=(len(batch),) + tuple(max_size))
    for i, b in enumerate(batch):
        sub_tensor = canvas[i]
        for d in range(dims):
            sub_tensor = sub_tensor.narrow(d, 0, b.size(d))
        sub_tensor.add_(b)
    return canvas


def collate_x_dict(lst_x_dict: List, *, device: Optional[str] = None) -> Dict:
    x = collate_tensor_with_padding([x_dict["x"] for x_dict in lst_x_dict])
    if device is not None:
        x = x.to(device)
    length = [x_dict["length"] for x_dict in lst_x_dict]
    mask = length_to_mask(length, device=x.device)
    return {"x": x, "length": length, "mask": mask}


class TMR(nn.Module):
    def __init__(
        self,
        motion_encoder: nn.Module,
        text_encoder: nn.Module,
        vae: bool,
        fact: Optional[float] = None,
        sample_mean: Optional[bool] = False,
    ) -> None:
        super().__init__()
        self.motion_encoder = motion_encoder
        self.text_encoder = text_encoder

        # sampling parameters
        self.vae = vae
        self.fact = fact if fact is not None else 1.0
        self.sample_mean = sample_mean

    def _find_encoder(self, inputs, modality):
        assert modality in ["text", "motion", "auto"]

        if modality == "text":
            return self.text_encoder
        elif modality == "motion":
            return self.motion_encoder

        m_nfeats = self.motion_encoder.nfeats
        t_nfeats = self.text_encoder.nfeats

        if m_nfeats == t_nfeats:
            raise ValueError(
                "Cannot automatically find the encoder, as they share the same input space."
            )

        nfeats = inputs["x"].shape[-1]
        if nfeats == m_nfeats:
            return self.motion_encoder
        elif nfeats == t_nfeats:
            return self.text_encoder
        else:
            raise ValueError("The inputs is not recognized.")

    def encode(
        self,
        inputs,
        modality: str = "auto",
        sample_mean: Optional[bool] = None,
        fact: Optional[float] = None,
        return_distribution: bool = False,
    ):
        sample_mean = self.sample_mean if sample_mean is None else sample_mean
        fact = self.fact if fact is None else fact

        # Encode the inputs
        encoder = self._find_encoder(inputs, modality)
        encoded = encoder(inputs)

        # Sampling
        if self.vae:
            dists = encoded.unbind(1)
            mu, logvar = dists
            if sample_mean:
                latent_vectors = mu
            else:
                # Reparameterization trick
                std = logvar.exp().pow(0.5)
                eps = std.data.new(std.size()).normal_()
                latent_vectors = mu + fact * eps * std
        else:
            dists = None
            latent_vectors, _ = encoded.unbind(1)

        if return_distribution:
            return latent_vectors, dists

        return latent_vectors


def _encoder_kwargs(cfg: Dict) -> Dict:
    return {k: v for k, v in cfg.items() if k != "_target_"}


def load_thmr(run_dir, ckpt_name: str = "last", device: str = "cpu"):
    """Build THMR from <run_dir>/config.json and load <run_dir>/logs/checkpoints/<ckpt_name>.ckpt.

    Returns the model (eval mode), the full config and the checkpoint epoch.
    """
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    model_cfg = cfg["model"]

    model = TMR(
        motion_encoder=ACTORStyleEncoder(**_encoder_kwargs(model_cfg["motion_encoder"])),
        text_encoder=ACTORStyleEncoder(**_encoder_kwargs(model_cfg["text_encoder"])),
        vae=model_cfg["vae"],
    )

    ckpt = torch.load(run_dir / "logs" / "checkpoints" / f"{ckpt_name}.ckpt",
                      map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"]
    for module_name in ["motion_encoder", "text_encoder"]:
        prefix = module_name + "."
        sub_state_dict = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
        getattr(model, module_name).load_state_dict(sub_state_dict, strict=True)

    return model.to(device).eval(), cfg, ckpt.get("epoch")
