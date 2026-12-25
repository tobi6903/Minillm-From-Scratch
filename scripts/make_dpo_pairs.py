"""Build preference pairs: sample several stories per prompt from the SFT model and
keep the best and worst according to the rubric."""

import os
import sys

import _bootstrap  # noqa: F401
import torch  # noqa: E402

from minillm import config, data  # noqa: E402
from minillm.evaluation.rubric import score  # noqa: E402
from minillm.evaluation.sampling import sample_and_score  # noqa: E402
from minillm.tokenizer import BPETokenizer  # noqa: E402
from minillm.training import engine  # noqa: E402




def main():
    p = config.parser(__doc__)
    p.add_argument("--model", default="runs/sft/final.pt")
    p.add_argument("--out", default="runs/dpo_pairs.npz")
    args = p.parse_args()
    cfg = config.load_config(args)
    d = cfg["dpo_pairs"]
    data_dir = cfg["data"]["dir"]
    tok = BPETokenizer.load(os.path.join(data_dir, "tokenizer.json"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = engine.load_model(args.model, device)

    source = data.ExampleData(os.path.join(data_dir, "dpo_prompts.npz"))
    prompts = [source[i][0] for i in range(len(source))]
    k = d["samples_per_prompt"]
    gen = torch.Generator(device=device).manual_seed(7)
    repeated = [pr for pr in prompts for _ in range(k)]
    scored = sample_and_score(model, tok, repeated, d["max_new_tokens"], d["temperature"], gen)

    chosen, rejected = [], []
    for i, prompt in enumerate(prompts):
        group = [(r, score(parts)) for r, parts in scored[i * k : (i + 1) * k] if r]
        if len(group) < 2:
            continue
        best = max(group, key=lambda g: g[1])
        worst = min(group, key=lambda g: g[1])
        if best[1] - worst[1] >= d["min_gap"]:
            chosen.append((prompt, best[0]))
            rejected.append((prompt, worst[0]))
    if not chosen:
        sys.exit("no pairs passed the score gap; raise samples_per_prompt or lower min_gap")
    data.ExampleData.save(args.out, [x for pair in zip(chosen, rejected) for x in pair])
    print(f"kept {len(chosen)} pairs from {len(prompts)} prompts -> {args.out}")


if __name__ == "__main__":
    main()
