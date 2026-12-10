"""RichPLM pilot encoder. Only amino-acid IDs and a padding mask enter the network."""

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Preset:
    width: int = 768
    layers: int = 16
    heads: int = 12
    feedforward: int = 3072
    rank: int = 128

    def to_dict(self):
        return asdict(self)


class ProteinTransformer(nn.Module):
    def __init__(self, preset):
        super().__init__()
        self.preset = preset
        d = preset.width
        self.pair_rank = preset.rank
        self.token_emb = nn.Embedding(23, d)
        self.pos_emb = nn.Embedding(512, d)
        layer = nn.TransformerEncoderLayer(
            d,
            preset.heads,
            preset.feedforward,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, preset.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.aa = nn.Linear(d, 20)
        self.three_di = nn.Linear(d, 20)
        self.distance_left_head = nn.Linear(d, preset.rank)
        self.distance_right_head = nn.Linear(d, preset.rank)
        self.distance_relpos_bias = nn.Embedding(512, 1)
        nn.init.zeros_(self.distance_relpos_bias.weight)

    def forward(self, ids, valid, *, objectives=(), return_hidden=True):
        pos = torch.arange(ids.size(1), device=ids.device)
        h = self.token_emb(ids) + self.pos_emb(pos)
        h = self.norm(self.encoder(h, src_key_padding_mask=~valid))
        out = {"aa_logits": self.aa(h)}
        if return_hidden:
            out["hidden"] = h
        if "3di" in objectives:
            out["three_di_logits"] = self.three_di(h)
        return out


def load_checkpoint_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = ProteinTransformer(Preset(**ck["architecture"]))
    model.load_state_dict(ck["model_state_dict"])
    return model.to(device).eval(), ck
