# Source:
#   get_sim_matrix, TMR:  https://github.com/leorebensabath/HandMDM/blob/main/TMR/src/model/tmr.py
#   encode, decode, forward, losses (from TEMOS):
#                         https://github.com/leorebensabath/HandMDM/blob/main/TMR/src/model/temos.py
#   load_thmr:            https://github.com/leorebensabath/HandMDM/blob/main/TMR/src/load.py
#   collate_x_dict:       https://github.com/leorebensabath/HandMDM/blob/main/TMR/src/data/collate.py
# (HandMDM's TMR folder is https://github.com/Mathux/TMR with small changes)
#
# Adaptations:
#   - TMR is a plain nn.Module, not a LightningModule: the project does not use Lightning.
#     The training loop that Lightning ran (training_step, validation, AdamW optimizer) is in
#     tmr_train.py. The computations (encode, decode, losses, their weights) are unchanged.
#   - TMR and TEMOS are merged into one class. compute_loss is TMR's with text_branch=True and
#     no frozen module, the setting of THMR's config; the text_branch=False / freeze_* options
#     are not ported.
#   - The motion decoder is optional: evaluation (load_thmr) builds the encoders only.
#   - build_tmr builds the model from the "model" part of a config.json (same layout as
#     THMR's), instead of hydra.instantiate.
#   - load_thmr builds the encoders from the run's config.json and loads their weights
#     directly from the checkpoint (motion_encoder.* / text_encoder.* keys),
#     strict per module. The original first split the checkpoint into "<ckpt>_weights/*.pt"
#     files on disk (extract_ckpt) and used Hydra; the loaded weights are the same.
#     Checkpoints written by tmr_train.py have the same keys, so load_thmr reads them too.
#   - get_sim_matrix, collate_x_dict, length_to_mask: verbatim.

import json
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .actor import ACTORStyleDecoder, ACTORStyleEncoder
from .losses import InfoNCE_with_filtering, KLLoss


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
    r"""TMR: Text-to-Motion Retrieval (https://mathis.petrovich.fr/tmr), built on TEMOS."""

    def __init__(
        self,
        motion_encoder: nn.Module,
        text_encoder: nn.Module,
        vae: bool,
        motion_decoder: Optional[nn.Module] = None,
        fact: Optional[float] = None,
        sample_mean: Optional[bool] = False,
        lmd: Dict = {"recons": 1.0, "latent": 1.0e-5, "kl": 1.0e-5, "contrastive": 0.1},
        temperature: float = 0.7,
        threshold_selfsim: float = 0.80,
        threshold_selfsim_metrics: float = 0.95,
    ) -> None:
        super().__init__()
        self.motion_encoder = motion_encoder
        self.text_encoder = text_encoder
        self.motion_decoder = motion_decoder

        # sampling parameters
        self.vae = vae
        self.fact = fact if fact is not None else 1.0
        self.sample_mean = sample_mean

        # losses (TEMOS)
        self.reconstruction_loss_fn = torch.nn.SmoothL1Loss(reduction="mean")
        self.latent_loss_fn = torch.nn.SmoothL1Loss(reduction="mean")
        self.kl_loss_fn = KLLoss()

        # lambda weighting for the losses
        self.lmd = lmd

        # adding the contrastive loss (TMR)
        self.contrastive_loss_fn = InfoNCE_with_filtering(
            temperature=temperature, threshold_selfsim=threshold_selfsim
        )
        self.threshold_selfsim_metrics = threshold_selfsim_metrics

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


    def decode(
        self,
        latent_vectors: Tensor,
        lengths: Optional[List[int]] = None,
        mask: Optional[Tensor] = None,
    ):
        mask = mask if mask is not None else length_to_mask(lengths, device=latent_vectors.device)
        z_dict = {"z": latent_vectors, "mask": mask}
        motions = self.motion_decoder(z_dict)
        return motions

    # Forward: X => motions
    def forward(
        self,
        inputs,
        lengths: Optional[List[int]] = None,
        mask: Optional[Tensor] = None,
        sample_mean: Optional[bool] = None,
        fact: Optional[float] = None,
        return_all: bool = False,
    ) -> List[Tensor]:
        # Encoding the inputs and sampling if needed
        latent_vectors, distributions = self.encode(
            inputs, sample_mean=sample_mean, fact=fact, return_distribution=True
        )
        # Decoding the latent vector: generating motions
        motions = self.decode(latent_vectors, lengths, mask)

        if return_all:
            return motions, latent_vectors, distributions
        return motions

    def compute_loss(self, batch: Dict, return_all=False) -> Dict:
        text_x_dict = batch["text_x_dict"]
        motion_x_dict = batch["motion_x_dict"]

        mask = motion_x_dict["mask"]
        ref_motions = motion_x_dict["x"]

        # sentence embeddings
        sent_emb = batch["sent_emb"]

        # text -> motion
        t_motions, t_latents, t_dists = self(text_x_dict, mask=mask, return_all=True)

        # motion -> motion
        m_motions, m_latents, m_dists = self(motion_x_dict, mask=mask, return_all=True)

        # Store all losses
        losses = {}

        # Reconstructions losses
        losses["recons"] = (
            + self.reconstruction_loss_fn(t_motions, ref_motions)  # text -> motion
            + self.reconstruction_loss_fn(m_motions, ref_motions)  # motion -> motion
        )

        # VAE losses
        if self.vae:
            # Create a centred normal distribution to compare with
            # logvar = 0 -> std = 1
            ref_mus = torch.zeros_like(m_dists[0])
            ref_logvar = torch.zeros_like(m_dists[1])
            ref_dists = (ref_mus, ref_logvar)

            losses["kl"] = (
                self.kl_loss_fn(m_dists, t_dists)  # motion_to_text
                + self.kl_loss_fn(t_dists, m_dists)  # text_to_motion
                + self.kl_loss_fn(m_dists, ref_dists)  # motion
                + self.kl_loss_fn(t_dists, ref_dists)  # text
            )

        # Latent manifold loss
        losses["latent"] = self.latent_loss_fn(t_latents, m_latents)

        # TMR: adding the contrastive loss
        losses["contrastive"] = self.contrastive_loss_fn(t_latents, m_latents, sent_emb)

        # Weighted average of the losses
        losses["loss"] = sum(
            self.lmd[x] * val for x, val in losses.items() if x in self.lmd
        )

        # Used for the validation step
        if return_all:
            return losses, t_latents, m_latents
        return losses

def _encoder_kwargs(cfg: Dict) -> Dict:
    return {k: v for k, v in cfg.items() if k != "_target_"}


def build_tmr(model_cfg: Dict, decoder: bool = True) -> TMR:
    """TMR from the "model" part of a config.json (THMR layout). decoder=False: encoders only."""
    keys = ["lmd", "temperature", "threshold_selfsim", "threshold_selfsim_metrics"]
    return TMR(
        motion_encoder=ACTORStyleEncoder(**_encoder_kwargs(model_cfg["motion_encoder"])),
        text_encoder=ACTORStyleEncoder(**_encoder_kwargs(model_cfg["text_encoder"])),
        motion_decoder=ACTORStyleDecoder(**_encoder_kwargs(model_cfg["motion_decoder"])) if decoder else None,
        vae=model_cfg["vae"],
        **{k: model_cfg[k] for k in keys if k in model_cfg},
    )


def load_thmr(run_dir, ckpt_name: str = "last", device: str = "cpu"):
    """Build THMR from <run_dir>/config.json and load <run_dir>/logs/checkpoints/<ckpt_name>.ckpt.

    Returns the model (eval mode), the full config and the checkpoint epoch.
    """
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    model_cfg = cfg["model"]

    model = build_tmr(model_cfg, decoder=False)

    ckpt = torch.load(run_dir / "logs" / "checkpoints" / f"{ckpt_name}.ckpt",
                      map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"]
    for module_name in ["motion_encoder", "text_encoder"]:
        prefix = module_name + "."
        sub_state_dict = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
        getattr(model, module_name).load_state_dict(sub_state_dict, strict=True)

    return model.to(device).eval(), cfg, ckpt.get("epoch")
