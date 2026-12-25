"""Download TinyStories, train the tokenizer and write token files."""

import itertools
import json
import os
import shutil
import sys

import _bootstrap  # noqa: F401
from minillm import config, data  # noqa: E402
from minillm.tokenizer import BPETokenizer  # noqa: E402


def encode_examples(tok, path, start, count, seq_len):
    """Instruction examples start..start+count of a file, skipping ones that don't fit."""
    out = []
    for doc in itertools.islice(data.iter_documents(path), start, None):
        parts = data.split_example(doc)
        if not parts:
            continue
        p = data.prompt_ids(tok, parts[0])
        r = data.response_ids(tok, parts[1])
        if len(p) + len(r) <= seq_len:
            out.append((p, r))
            if len(out) >= count:
                break
    return out


def main():
    p = config.parser(__doc__)
    args = p.parse_args()
    cfg = config.load_config(args)
    d = cfg["data"]
    out, raw = d["dir"], d["raw_dir"]
    os.makedirs(out, exist_ok=True)
    meta_path = os.path.join(out, "meta.json")
    if os.path.exists(meta_path):
        print(f"{out} already prepared")
        return

    def source(name):
        local = d.get("files", {}).get(name)  # lets you use your own text files
        return local if local else data.download(name, raw)

    train_txt, valid_txt = source("train.txt"), source("valid.txt")
    tok_path = os.path.join(out, "tokenizer.json")
    if os.path.exists(tok_path):
        tok = BPETokenizer.load(tok_path)
    else:
        print(f"training tokenizer on {d['tokenizer_docs']} stories", flush=True)
        tok = BPETokenizer.train(data.iter_documents(train_txt, d["tokenizer_docs"]),
                                 d["vocab_size"], verbose=True)
        tok.save(tok_path)
    print(f"vocabulary: {tok.vocab_size}")

    meta = {"vocab_size": tok.vocab_size}
    for split, path, limit in (("train", train_txt, d.get("max_train_docs")),
                               ("val", valid_txt, d.get("max_val_docs"))):
        print(f"encoding {split}", flush=True)
        n, nb = data.encode_file(tok, path, os.path.join(out, f"{split}.bin"), limit)
        meta[split] = {"tokens": n, "bytes": nb}
        print(f"  {n:,} tokens, {nb / n:.2f} bytes/token")

    if d.get("instruct", True):
        itrain, ivalid = source("instruct_train.txt"), source("instruct_valid.txt")
        seq = cfg["sft"]["seq_len"]
        splits = {
            "sft_train": (itrain, 0, d["sft_examples"]),
            # three disjoint slices of the validation file
            "sft_val": (ivalid, 0, d["sft_val_examples"]),
            "dpo_prompts": (ivalid, d["sft_val_examples"] * 2, d["dpo_prompts"]),
            "eval_prompts": (ivalid, d["sft_val_examples"] * 2 + d["dpo_prompts"] * 2,
                             d["eval_prompts"]),
        }
        for name, (path, start, count) in splits.items():
            print(f"encoding {name}", flush=True)
            examples = encode_examples(tok, path, start, count, seq)
            if not examples:
                sys.exit(f"no examples for {name}: check {path}")
            data.ExampleData.save(os.path.join(out, f"{name}.npz"), examples)
            meta[name] = len(examples)

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    if d.get("delete_raw") and os.path.isdir(raw):
        shutil.rmtree(raw)
    print("data ready")


if __name__ == "__main__":
    main()
