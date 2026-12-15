# Source: https://github.com/leorebensabath/HandMDM/blob/main/TMR/src/model/text_encoder.py
# Adaptations:
#   - Only the token-embedding forward is kept (THMR uses non-pooled distilbert-base-uncased
#     token embeddings, 768D); forward_pooling (sentence embeddings) is not used.
#   - The Hugging Face cache_dir hard-coded to the authors' cluster is removed: the model
#     goes to the default Hugging Face cache (~/.cache/huggingface).
#   - The model name/path comes from the THMR config (data.text_to_token_emb.modelname).
# The computation (tokenizer -> last_hidden_state, length from the attention mask) is unchanged.

import os
from typing import Dict, List

import torch
import torch.nn as nn


class TextToEmb(nn.Module):
    def __init__(self, modelpath: str = "distilbert-base-uncased", device: str = "cpu") -> None:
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

        encoded_inputs = self.tokenizer(texts, return_tensors="pt", padding=True)
        output = self.text_model(**encoded_inputs.to(device))
        length = encoded_inputs.attention_mask.to(dtype=bool).sum(1)

        if squeeze:
            x_dict = {"x": output.last_hidden_state[0], "length": length[0]}
        else:
            x_dict = {"x": output.last_hidden_state, "length": length}
        return x_dict
