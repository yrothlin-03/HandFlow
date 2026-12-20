# Source: https://github.com/leorebensabath/HandMDM/blob/main/TMR/src/model/text_encoder.py
# Adaptations:
#   - The Hugging Face cache_dir hard-coded to the authors' cluster is removed: the model
#     goes to the default Hugging Face cache (~/.cache/huggingface).
#   - The model name/path comes from the THMR config (data.text_to_token_emb.modelname).
#   - The tokenizer truncates at the model's maximum length (512 tokens for DistilBERT/MPNet).
#     Without it, a longer text makes the model crash; shorter texts are unchanged.
#     BOBSL3DT texts are far below; it matters for long HandX texts.
# The computations are unchanged: token embeddings (forward: last_hidden_state, length from
# the attention mask, used by THMR's text encoder) and sentence embeddings (forward_pooling,
# mean_pooling=True: masked mean + L2 norm, used to filter wrong negatives in training).

import os
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class TextToEmb(nn.Module):
    def __init__(
        self, modelpath: str = "distilbert-base-uncased", mean_pooling: bool = False, device: str = "cpu"
    ) -> None:
        super().__init__()

        self.device = device
        from transformers import AutoModel, AutoTokenizer
        from transformers import logging

        logging.set_verbosity_error()

        # Tokenizer
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        self.tokenizer = AutoTokenizer.from_pretrained(modelpath)

        # Text model
        self.text_model = AutoModel.from_pretrained(modelpath)
        self.text_encoded_dim = self.text_model.config.hidden_size

        if mean_pooling:
            self.forward = self.forward_pooling

        # put it in eval mode by default
        self.eval()

        # Freeze the weights just in case
        for param in self.parameters():
            param.requires_grad = False

        self.to(device)

    def train(self, mode: bool = True) -> nn.Module:
        # override it to be always false
        self.training = False
        for module in self.children():
            module.train(False)
        return self

    @torch.no_grad()
    def forward(self, texts: List[str], device=None) -> Dict:
        device = device if device is not None else self.device

        squeeze = False
        if isinstance(texts, str):
            texts = [texts]
            squeeze = True

        encoded_inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
        output = self.text_model(**encoded_inputs.to(device))
        length = encoded_inputs.attention_mask.to(dtype=bool).sum(1)

        if squeeze:
            x_dict = {"x": output.last_hidden_state[0], "length": length[0]}
        else:
            x_dict = {"x": output.last_hidden_state, "length": length}
        return x_dict

    @torch.no_grad()
    def forward_pooling(self, texts: List[str], device=None) -> Tensor:
        device = device if device is not None else self.device

        squeeze = False
        if isinstance(texts, str):
            texts = [texts]
            squeeze = True

        # From: https://huggingface.co/sentence-transformers/all-mpnet-base-v2
        encoded_inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
        output = self.text_model(**encoded_inputs.to(device))
        attention_mask = encoded_inputs["attention_mask"]

        # Mean Pooling - Take attention mask into account for correct averaging
        token_embeddings = output["last_hidden_state"]
        input_mask_expanded = (
            attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        )
        sentence_embeddings = torch.sum(
            token_embeddings * input_mask_expanded, 1
        ) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        # Normalize embeddings
        sentence_embeddings = F.normalize(sentence_embeddings, p=2, dim=1)
        if squeeze:
            sentence_embeddings = sentence_embeddings[0]
        return sentence_embeddings
