"""Pretrain the language model. Multi-GPU: torchrun --nproc_per_node=2 scripts/train.py"""

import json
import os
import sys

import _bootstrap  # noqa: F401
from minillm import config  # noqa: E402
from minillm.data import TokenData  # noqa: E402
from minillm.model import ModelConfig, Transformer  # noqa: E402
from minillm.training import engine  # noqa: E402
from minillm.training.losses import lm_loss  # noqa: E402


def main():
    p = config.parser(__doc__)
    p.add_argument("--out", default="runs/pretrain")
    p.add_argument("--max-hours", type=float)
    args = p.parse_args()
    cfg = config.load_config(args)
    tcfg = engine.TrainConfig.from_dict(cfg["train"])
    data_dir = cfg["data"]["dir"]
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)

    rt = engine.Runtime()
    engine.seed_everything(tcfg.seed)
    model = Transformer(ModelConfig.from_dict(
        {**cfg["model"], "vocab_size": meta["vocab_size"], "max_len": tcfg.seq_len}))

    train_data = TokenData(os.path.join(data_dir, "train.bin"), tcfg.seq_len, tcfg.batch_size, tcfg.seed)
    val_data = TokenData(os.path.join(data_dir, "val.bin"), tcfg.seq_len, tcfg.batch_size, seed=1234)

    def loss_fn(net, batch):
        x, y = batch
        return lm_loss(net(x), y), y.numel()

    def val_fn(m):
        total = 0.0
        for i in range(tcfg.eval_batches):
            x, y = (t.to(rt.device) for t in val_data.batch(i))
            with rt.autocast():
                total += lm_loss(m(x), y).item()
        return total / tcfg.eval_batches

    done = engine.train(rt, model, tcfg, args.out, train_data.batch, loss_fn, val_fn,
                        config.deadline_from(args.max_hours),
                        meta["val"]["bytes"] / meta["val"]["tokens"])
    rt.close()
    sys.exit(0 if done else 3)


if __name__ == "__main__":
    main()
