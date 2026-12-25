"""Compare instruction-following of checkpoints on held-out prompts."""

import json
import os

import _bootstrap  # noqa: F401
import torch  # noqa: E402

from minillm import config, data  # noqa: E402
from minillm.evaluation.rubric import score  # noqa: E402
from minillm.evaluation.sampling import sample_and_score  # noqa: E402
from minillm.tokenizer import BPETokenizer  # noqa: E402
from minillm.training import engine  # noqa: E402


def main():
    p = config.parser(__doc__)
    p.add_argument("--models", nargs="+", default=["sft=runs/sft/final.pt", "dpo=runs/dpo/final.pt"],
                   metavar="name=path")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    cfg = config.load_config(args)
    data_dir = cfg["data"]["dir"]
    tok = BPETokenizer.load(os.path.join(data_dir, "tokenizer.json"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    held_out = data.ExampleData(os.path.join(data_dir, "eval_prompts.npz"))
    prompts = [held_out[i][0] for i in range(len(held_out))]
    os.makedirs(args.out, exist_ok=True)

    results, samples = {}, {}
    for item in args.models:
        name, path = item.split("=", 1)
        model = engine.load_model(path, device)
        gen = torch.Generator(device=device).manual_seed(11)  # same noise for every model
        scored = sample_and_score(model, tok, prompts, cfg["dpo_pairs"]["max_new_tokens"],
                                  cfg["dpo_pairs"]["temperature"], gen)
        keys = scored[0][1].keys()
        results[name] = {k: sum(s[1][k] for s in scored) / len(scored) for k in keys}
        results[name]["score"] = sum(score(s[1]) for s in scored) / len(scored)
        results[name]["length"] = sum(len(s[0]) for s in scored) / len(scored)
        samples[name] = [tok.decode(s[0]) for s in scored[:5]]

    with open(os.path.join(args.out, "eval.json"), "w") as f:
        json.dump(results, f, indent=2)
    columns = list(next(iter(results.values())))
    lines = ["| model | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for name, r in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{r[c]:.3f}" for c in columns) + " |")
    lines.append(f"\nMeasured on {len(prompts)} held-out prompts with a rule-based rubric.\n")
    for i in range(min(5, len(prompts))):
        lines.append(f"## Prompt {i + 1}\n\n```\n{tok.decode(prompts[i])}\n```\n")
        for name in results:
            lines.append(f"**{name}**\n\n{samples[name][i]}\n")
    with open(os.path.join(args.out, "eval.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines[: len(results) + 3]))


if __name__ == "__main__":
    main()
