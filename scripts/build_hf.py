"""Assemble the two Hugging Face upload folders: model weights and demo Space.

python scripts/build_hf.py --user YOUR_HF_NAME
"""

import argparse
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def copy_filled(source, target, repo):
    with open(os.path.join(ROOT, source), encoding="utf-8") as f:
        text = f.read().replace("__MODEL_REPO__", repo)
    with open(target, "w", encoding="utf-8") as f:
        f.write(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--user", required=True, help="your Hugging Face user name")
    p.add_argument("--name", default="minillm")
    args = p.parse_args()
    repo = f"{args.user}/{args.name}"
    out = os.path.join(ROOT, "archive", "hf")
    shutil.rmtree(out, ignore_errors=True)
    model, space = os.path.join(out, "model"), os.path.join(out, "space")
    os.makedirs(model)
    os.makedirs(space)

    for stage in ("pretrain", "sft", "dpo"):
        shutil.copy(os.path.join(ROOT, "runs", stage, "final.pt"), os.path.join(model, f"{stage}.pt"))
    shutil.copy(os.path.join(ROOT, "data", "base", "tokenizer.json"), model)
    copy_filled("demo/MODEL_CARD.md", os.path.join(model, "README.md"), repo)

    shutil.copytree(os.path.join(ROOT, "minillm"), os.path.join(space, "minillm"),
                    ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"))
    copy_filled("demo/app.py", os.path.join(space, "app.py"), repo)
    copy_filled("demo/SPACE_README.md", os.path.join(space, "README.md"), repo)
    with open(os.path.join(space, "requirements.txt"), "w") as f:
        f.write("torch>=2.8\nnumpy\nhuggingface_hub\n")

    print(f"model files: {model}\nSpace files: {space}\nmodel repo:  {repo}")


if __name__ == "__main__":
    main()
