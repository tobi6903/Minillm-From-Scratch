import torch
from helpers import small

from minillm.training import engine, losses


def test_dpo_loss():
    zero = torch.zeros(3)
    assert torch.isclose(losses.dpo_loss(zero, zero, zero, zero, 0.1), torch.log(torch.tensor(2.0)))
    assert losses.dpo_loss(zero + 5, zero, zero, zero, 1.0) < losses.dpo_loss(zero, zero + 5, zero, zero, 1.0)


def test_resume_matches_uninterrupted_run(tmp_path):
    cfg = engine.TrainConfig(seq_len=16, batch_size=2, global_batch=4, max_steps=6,
                             warmup_steps=2, save_every=2, eval_every=100, log_every=1)

    def get_batch(index, rank):
        g = torch.Generator().manual_seed(index)
        x = torch.randint(0, 50, (2, 17), generator=g)
        return x[:, :-1], x[:, 1:]

    def loss_fn(net, batch):
        return losses.lm_loss(net(batch[0]), batch[1]), batch[1].numel()

    rt = engine.Runtime()
    rt.device, rt.amp = torch.device("cpu"), False  # exact comparison needs determinism
    full = small()
    assert engine.train(rt, full, cfg, str(tmp_path / "full"), get_batch, loss_fn)
    part = small()
    assert not engine.train(rt, part, cfg, str(tmp_path / "part"), get_batch, loss_fn, deadline=0)
    resumed = small()
    assert engine.train(rt, resumed, cfg, str(tmp_path / "part"), get_batch, loss_fn)
    for a, b in zip(full.parameters(), resumed.parameters()):
        assert torch.allclose(a, b, atol=1e-6)
