"""Instruction data: chat format, padding and on-disk (prompt, response) pairs."""

import numpy as np
import torch

IGNORE = -100


# ---------- chat format ----------
def split_example(doc):
    """TinyStoriesInstruct document -> (instruction, story), or None."""
    head, sep, story = doc.partition("Story:")
    head, story = head.strip(), story.strip()
    if not sep or not head or not story:
        return None
    return head, story


def prompt_ids(tok, instruction):
    return [tok.user_id] + tok.encode(instruction) + [tok.assistant_id]


def response_ids(tok, story):
    return tok.encode(story) + [tok.end_id]


def pad_batch(pairs, pad_id, seq_len):
    """pairs of (prompt, response) -> inputs, labels. Only responses are scored."""
    width = max(len(p) + len(r) for p, r in pairs) - 1
    width = min(width, seq_len)
    x = torch.full((len(pairs), width), pad_id, dtype=torch.long)
    y = torch.full((len(pairs), width), IGNORE, dtype=torch.long)
    for i, (p, r) in enumerate(pairs):
        ids = list(p) + list(r)
        inp = ids[:-1][:width]
        tgt = ids[1:][:width]
        x[i, : len(inp)] = torch.tensor(inp)
        y[i, : len(tgt)] = torch.tensor(tgt)
        y[i, : len(p) - 1] = IGNORE
    return x, y


class ExampleData:
    """(prompt, response) pairs stored as one flat token array plus offsets."""

    def __init__(self, path):
        z = np.load(path)
        self.tokens, self.offsets, self.prompt_len = z["tokens"], z["offsets"], z["prompt_len"]

    def __len__(self):
        return len(self.prompt_len)

    def __getitem__(self, i):
        ids = self.tokens[self.offsets[i] : self.offsets[i + 1]].tolist()
        n = int(self.prompt_len[i])
        return ids[:n], ids[n:]

    @staticmethod
    def save(path, examples):
        lengths = [len(p) + len(r) for p, r in examples]
        np.savez(
            path,
            tokens=np.concatenate([np.asarray(p + r, dtype=np.uint16) for p, r in examples]),
            offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64),
            prompt_len=np.asarray([len(p) for p, _ in examples], dtype=np.int32),
        )
