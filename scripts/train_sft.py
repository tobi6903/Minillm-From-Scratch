"""Instruction tuning: continue from the pretrained weights on (instruction, story) pairs."""

import os
import sys

import _bootstrap  # noqa: F401
import torch  # noqa: E402

from minillm import config, data  # noqa: E402
from minillm.model import ModelConfig, Transformer  # noqa: E402
from minillm.tokenizer import BPETokenizer  # noqa: E402
from minillm.training import engine  # noqa: E402
from minillm.training.losses import lm_loss  # noqa: E402


def main():
    p = config.parser(__doc__)
    p.add_argument("--init", default="runs/pretrain/final.pt",
                   help="pretrained weights, or 'none' to train from random weights (ablation)")
    p.add_argument("--out", default="runs/sft")
    p.add_argument("--max-hours", type=float)
    args = p.parse_args()
    cfg = config.load_config(args)
    tcfg = engine.TrainConfig.from_dict(cfg["sft"])
    data_dir = cfg["data"]["dir"]
    tok = BPETokenizer.load(os.path.join(data_dir, "tokenizer.json"))

    rt = engine.Runtime()
    engine.seed_everything(tcfg.seed)
    if args.init == "none":
        model = Transformer(ModelConfig.from_dict(
            {**cfg["model"], "vocab_size": tok.vocab_size, "max_len": tcfg.seq_len}))
    else:
        model = engine.load_model(args.init)

    train_set = data.ExampleData(os.path.join(data_dir, "sft_train.npz"))
    val_set = data.ExampleData(os.path.join(data_dir, "sft_val.npz"))

    def make_batch(dataset, index, rank):
        g = torch.Generator().manual_seed(tcfg.seed * 1_000_003 + index * 101 + rank)
        picks = torch.randint(0, len(dataset), (tcfg.batch_size,), generator=g).tolist()
        return data.pad_batch([dataset[i] for i in picks], tok.pad_id, tcfg.seq_len)

    def loss_fn(net, batch):
        x, y = batch
        return lm_loss(net(x), y), (y != data.IGNORE).sum()

    def val_fn(m):
        total = 0.0
        for i in range(tcfg.eval_batches):
            x, y = (t.to(rt.device) for t in make_batch(val_set, i, 0))
            with rt.autocast():
                total += lm_loss(m(x), y).item()
        return total / tcfg.eval_batches

    done = engine.train(rt, model, tcfg, args.out,
                        lambda i, r: make_batch(train_set, i, r), loss_fn, val_fn,
                        config.deadline_from(args.max_hours))
    rt.close()
    sys.exit(0 if done else 3)


if __name__ == "__main__":
    main()
