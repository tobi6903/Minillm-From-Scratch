"""Byte-level BPE, written from scratch.

Text is split into word-like chunks by a regex. Each chunk starts as its raw
UTF-8 bytes (ids 0-255); training repeatedly merges the most frequent adjacent
pair into a new id. Merges never cross chunk boundaries.
"""

import heapq
import json
import re
from collections import Counter, defaultdict

# contractions | words | single digits | punctuation | whitespace
CHUNK_RE = re.compile(
    r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"
)

SPECIAL_TOKENS = ["<|endoftext|>", "<|user|>", "<|assistant|>", "<|end|>", "<|pad|>"]


def _merge(ids, pair, new_id):
    out, i, n = [], 0, len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges=()):
        self.merges = [tuple(m) for m in merges]
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.token_bytes = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.token_bytes.append(self.token_bytes[a] + self.token_bytes[b])
        self.special = {t: len(self.token_bytes) + i for i, t in enumerate(SPECIAL_TOKENS)}
        self._special_by_id = {i: t for t, i in self.special.items()}
        self._special_re = re.compile("(" + "|".join(map(re.escape, SPECIAL_TOKENS)) + ")")
        self._cache = {}

    @property
    def vocab_size(self):
        return len(self.token_bytes) + len(SPECIAL_TOKENS)

    @property
    def eot_id(self):
        return self.special["<|endoftext|>"]

    @property
    def user_id(self):
        return self.special["<|user|>"]

    @property
    def assistant_id(self):
        return self.special["<|assistant|>"]

    @property
    def end_id(self):
        return self.special["<|end|>"]

    @property
    def pad_id(self):
        return self.special["<|pad|>"]

    # ---- training ----
    @classmethod
    def train(cls, texts, vocab_size, verbose=False):
        """Learn merges from an iterable of strings."""
        n_merges = vocab_size - 256 - len(SPECIAL_TOKENS)
        if n_merges < 0:
            raise ValueError(f"vocab_size must be at least {256 + len(SPECIAL_TOKENS)}")
        counts = Counter()
        for text in texts:
            counts.update(CHUNK_RE.findall(text))
        words = [list(chunk.encode("utf-8")) for chunk in counts]
        freqs = list(counts.values())

        pair_counts = Counter()
        where = defaultdict(set)  # pair -> indices of words that may contain it
        for w, ids in enumerate(words):
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += freqs[w]
                where[pair].add(w)
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        merges = []
        while len(merges) < n_merges and heap:
            neg, pair = heapq.heappop(heap)
            current = pair_counts.get(pair, 0)
            if current != -neg:  # stale heap entry
                if current > 0:
                    heapq.heappush(heap, (-current, pair))
                continue
            if current < 2:
                break
            new_id = 256 + len(merges)
            merges.append(pair)
            changed = set()
            for w in where.pop(pair, ()):
                old = words[w]
                new = _merge(old, pair, new_id)
                if len(new) == len(old):
                    continue
                f = freqs[w]
                for p in zip(old, old[1:]):
                    pair_counts[p] -= f
                    changed.add(p)
                for p in zip(new, new[1:]):
                    pair_counts[p] += f
                    where[p].add(w)
                    changed.add(p)
                words[w] = new
            for p in changed:
                if pair_counts[p] > 0:
                    heapq.heappush(heap, (-pair_counts[p], p))
                else:
                    del pair_counts[p]
            if verbose and len(merges) % 500 == 0:
                print(f"  {len(merges)}/{n_merges} merges", flush=True)
        return cls(merges)

    # ---- encode / decode ----
    def _encode_chunk(self, chunk):
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            best = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            if best not in self.ranks:
                break
            ids = _merge(ids, best, 256 + self.ranks[best])
        if len(self._cache) < 500_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text, allow_special=False):
        """Text to ids. Special-token strings are only honoured if allow_special."""
        parts = self._special_re.split(text) if allow_special else [text]
        ids = []
        for part in parts:
            if allow_special and part in self.special:
                ids.append(self.special[part])
            else:
                for chunk in CHUNK_RE.findall(part):
                    ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids, skip_special=True):
        out = bytearray()
        for i in ids:
            if i < len(self.token_bytes):
                out += self.token_bytes[i]
            elif not skip_special and i in self._special_by_id:
                out += self._special_by_id[i].encode()
        return out.decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"merges": self.merges}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f)["merges"])
