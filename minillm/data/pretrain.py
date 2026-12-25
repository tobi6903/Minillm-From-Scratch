"""Data pipeline: download -> tokenize -> memory-mapped uint16 files -> batches."""

import multiprocessing as mp
import os
import urllib.request

import numpy as np
import torch

from ..tokenizer import BPETokenizer

HF = "https://huggingface.co/datasets/roneneldan"
URLS = {
    "train.txt": f"{HF}/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
    "valid.txt": f"{HF}/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
    "instruct_train.txt": f"{HF}/TinyStoriesInstruct/resolve/main/TinyStories-Instruct-train.txt",
    "instruct_valid.txt": f"{HF}/TinyStoriesInstruct/resolve/main/TinyStories-Instruct-valid.txt",
}
EOT = "<|endoftext|>"


def download(name, raw_dir):
    os.makedirs(raw_dir, exist_ok=True)
    path = os.path.join(raw_dir, name)
    if os.path.exists(path):
        return path
    print(f"downloading {URLS[name]}", flush=True)
    urllib.request.urlretrieve(URLS[name], path + ".part")
    os.replace(path + ".part", path)
    return path


def iter_documents(path, max_docs=None, block=1 << 20):
    """Stream <|endoftext|>-separated documents without loading the whole file."""
    buf, n = "", 0
    with open(path, encoding="utf-8", errors="replace") as f:
        while True:
            chunk = f.read(block)
            buf += chunk
            parts = buf.split(EOT)
            buf = parts.pop() if chunk else ""
            for doc in parts:
                doc = doc.strip()
                if doc:
                    yield doc
                    n += 1
                    if max_docs and n >= max_docs:
                        return
            if not chunk:
                return


_worker_tok = None


def _init_worker(merges):
    global _worker_tok
    _worker_tok = BPETokenizer(merges)


def _encode_doc(doc):
    ids = _worker_tok.encode(doc)
    ids.append(_worker_tok.eot_id)
    return np.asarray(ids, dtype=np.uint16).tobytes(), len(doc.encode("utf-8"))


def encode_file(tok, txt_path, bin_path, max_docs=None, workers=None):
    """Tokenize a text file into a flat uint16 file. Returns (n_tokens, n_bytes)."""
    assert tok.vocab_size <= 65536
    workers = workers or os.cpu_count() or 1
    n_tokens = n_bytes = 0
    with open(bin_path + ".part", "wb") as out, mp.Pool(
        workers, initializer=_init_worker, initargs=(tok.merges,)
    ) as pool:
        for blob, nb in pool.imap(_encode_doc, iter_documents(txt_path, max_docs), chunksize=256):
            out.write(blob)
            n_tokens += len(blob) // 2
            n_bytes += nb
    os.replace(bin_path + ".part", bin_path)
    return n_tokens, n_bytes


class TokenData:
    """Random fixed-length windows from a token file.

    The windows for a batch depend only on (seed, step, rank), so a resumed run
    sees exactly the batches an uninterrupted run would have seen.
    """

    def __init__(self, bin_path, seq_len, batch_size, seed=0):
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        if len(self.data) <= seq_len + 1:
            raise ValueError(f"{bin_path} has only {len(self.data)} tokens")
        self.seq_len, self.batch_size, self.seed = seq_len, batch_size, seed

    def batch(self, index, rank=0):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + index * 101 + rank)
        starts = torch.randint(0, len(self.data) - self.seq_len - 1, (self.batch_size,), generator=g)
        x = np.stack([self.data[s : s + self.seq_len + 1] for s in starts.tolist()]).astype(np.int64)
        x = torch.from_numpy(x)
        return x[:, :-1], x[:, 1:]
