"""Direct Preference Optimization against a frozen copy of the SFT model."""

import os
import sys

import _bootstrap  # noqa: F401
import torch  # noqa: E402

from minillm import config, data  # noqa: E402
from minillm.tokenizer import BPETokenizer  # noqa: E402
from minillm.training import engine  # noqa: E402
from minillm.training.losses import dpo_loss, sequence_logprob  # noqa: E402


def main():
    p = config.parser(__doc__)
    p.add_argument("--init", default="runs/sft/final.pt")
    p.add_argument("--pairs", default="runs/dpo_pairs.npz")
    p.add_argument("--out", default="runs/dpo")
    p.add_argument("--max-hours", type=float)
    args = p.parse_args()
    cfg = config.load_config(args)
    section = dict(cfg["dpo"])
    beta = section.pop("beta")
    tcfg = engine.TrainConfig.from_dict(section)
    tok = BPETokenizer.load(os.path.join(cfg["data"]["dir"], "tokenizer.json"))

    rt = engine.Runtime()
    engine.seed_everything(tcfg.seed)
    model = engine.load_model(args.init)
    if model.cfg.dropout:
        sys.exit("DPO expects a model without dropout")
    reference = engine.load_model(args.init, rt.device).eval().requires_grad_(False)
    pairs = data.ExampleData(args.pairs)  # chosen, rejected, chosen, rejected, ...
    n_pairs = len(pairs) // 2

    def get_batch(index, rank):
        g = torch.Generator().manual_seed(tcfg.seed * 1_000_003 + index * 101 + rank)
        picks = torch.randint(0, n_pairs, (tcfg.batch_size,), generator=g).tolist()
        rows = [pairs[2 * i] for i in picks] + [pairs[2 * i + 1] for i in picks]
        return data.pad_batch(rows, tok.pad_id, tcfg.seq_len)

    def loss_fn(net, batch):
        x, y = batch
        with torch.no_grad():
            ref = sequence_logprob(reference(x), y)
        policy = sequence_logprob(net(x), y)
        half = len(x) // 2
        loss = dpo_loss(policy[:half], policy[half:], ref[:half], ref[half:], beta)
        return loss, (y != data.IGNORE).sum()

    done = engine.train(rt, model, tcfg, args.out, get_batch, loss_fn,
                        deadline=config.deadline_from(args.max_hours))
    rt.close()
    sys.exit(0 if done else 3)


if __name__ == "__main__":
    main()
