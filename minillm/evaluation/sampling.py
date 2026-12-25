"""Sample replies for a set of prompts and score them."""

from ..model import generate
from .rubric import rubric


def sample_and_score(model, tok, prompts, max_new, temperature, generator, batch=64):
    """For each prompt id list: (response ids, rubric parts)."""
    out = []
    for i in range(0, len(prompts), batch):
        chunk = prompts[i : i + batch]
        replies = generate(model, chunk, max_new, tok.end_id, temperature, generator=generator,
                           pad_id=tok.pad_id)
        for p, r in zip(chunk, replies):
            instruction = tok.decode(p)
            finished = bool(r) and r[-1] == tok.end_id
            out.append((r, rubric(instruction, tok.decode(r), finished)))
    return out
