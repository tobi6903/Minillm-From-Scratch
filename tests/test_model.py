import torch
from helpers import VARIANTS, small

from minillm.model import ModelConfig, Transformer, generate


def test_future_tokens_do_not_leak():
    for kw in VARIANTS:
        model = small(**kw).eval()
        a = torch.randint(0, 50, (2, 16))
        b = a.clone()
        b[:, 10:] = (b[:, 10:] + 1) % 50
        with torch.no_grad():
            assert torch.allclose(model(a)[:, :10], model(b)[:, :10], atol=1e-5), kw


def test_cached_left_padded_generation_matches_full_forward():
    for kw in VARIANTS:
        model = small(**kw)
        prompts = [[1, 2, 3], [4, 5, 6, 7, 8, 9]]
        batched = generate(model, prompts, 6, stop_id=-1, temperature=0)
        for prompt, out in zip(prompts, batched):
            ids = list(prompt)
            model.eval()
            with torch.no_grad():
                for _ in range(6):
                    ids.append(int(model(torch.tensor([ids]))[0, -1].argmax()))
            assert out == ids[len(prompt):], kw


def test_parameter_counts_of_shipped_configs():
    cfg = ModelConfig(vocab_size=8192, d_model=512, n_layers=10, n_heads=8)
    assert 20e6 <= Transformer(cfg).num_params() <= 50e6
    cfg = ModelConfig(vocab_size=8192, d_model=384, n_layers=10, n_heads=8)
    assert 20e6 <= Transformer(cfg).num_params() <= 50e6
