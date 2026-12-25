import torch

from minillm.model import ModelConfig, Transformer


def small(**kw):
    torch.manual_seed(0)
    return Transformer(ModelConfig(vocab_size=50, d_model=32, n_layers=2, n_heads=4, max_len=32, **kw))


VARIANTS = [{}, {"norm": "layer"}, {"ffn": "gelu"}, {"pos": "learned"}, {"pos": "none"},
            {"prenorm": False}, {"tie_weights": False}]
