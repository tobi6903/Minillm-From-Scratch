"""Try the model: python scripts/chat.py --model runs/dpo/final.pt --words "dog,ball,happy" """

import argparse

import _bootstrap  # noqa: F401
from minillm import data  # noqa: E402
from minillm.model import generate  # noqa: E402
from minillm.tokenizer import BPETokenizer  # noqa: E402
from minillm.training import engine  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="runs/dpo/final.pt")
    p.add_argument("--tokenizer", default="data/base/tokenizer.json")
    p.add_argument("--words", default="dog,ball,happy")
    p.add_argument("--features", default="Dialogue")
    p.add_argument("--summary", default="")
    p.add_argument("--temperature", type=float, default=0.8)
    args = p.parse_args()

    lines = [f"Features: {args.features}"] if args.features else []
    lines.append("Words: " + ", ".join(w.strip() for w in args.words.split(",")))
    if args.summary:
        lines.append(f"Summary: {args.summary}")
    instruction = "\n\n".join(lines)

    tok = BPETokenizer.load(args.tokenizer)
    model = engine.load_model(args.model)
    reply = generate(model, [data.prompt_ids(tok, instruction)], 400, tok.end_id,
                     args.temperature, pad_id=tok.pad_id)[0]
    print(instruction, "\n\n" + tok.decode(reply))


if __name__ == "__main__":
    main()
