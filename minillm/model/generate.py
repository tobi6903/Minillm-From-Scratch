"""Batched sampling with a KV cache."""

import torch


@torch.no_grad()
def generate(model, prompts, max_new_tokens, stop_id, temperature=0.8, top_k=50,
             generator=None, pad_id=0):
    """prompts: list of id lists. Returns a list of new-token id lists.

    Each list ends with stop_id if the model finished on its own.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    limit = model.cfg.max_len
    keep = limit - 1
    prompts = [p[-keep:] for p in prompts]
    width = max(len(p) for p in prompts)
    new = min(max_new_tokens, limit - width)

    idx = torch.full((len(prompts), width), pad_id, dtype=torch.long, device=device)
    valid = torch.zeros_like(idx, dtype=torch.bool)
    for i, p in enumerate(prompts):  # left padding
        idx[i, width - len(p):] = torch.tensor(p, device=device)
        valid[i, width - len(p):] = True
    positions = (valid.long().cumsum(1) - 1).clamp(min=0)
    caches = [{} for _ in model.blocks]
    done = torch.zeros(len(prompts), dtype=torch.bool, device=device)
    out = []
    step_idx, step_pos = idx, positions
    for _ in range(new):
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(step_idx, positions=step_pos, key_valid=valid, caches=caches)
        logits = logits[:, -1].float()
        if temperature <= 0:
            nxt = logits.argmax(-1)
        else:
            logits = logits / temperature
            if top_k:
                kth = logits.topk(min(top_k, logits.size(-1))).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(logits.softmax(-1), 1, generator=generator)[:, 0]
        nxt = torch.where(done, torch.full_like(nxt, pad_id), nxt)
        out.append(nxt)
        done |= nxt == stop_id
        if done.all():
            break
        step_idx = nxt[:, None]
        step_pos = positions[:, -1:] + 1
        positions = torch.cat([positions, step_pos], 1)
        valid = torch.cat([valid, torch.ones_like(nxt, dtype=torch.bool)[:, None]], 1)
    model.train(was_training)

    rows = torch.stack(out, 1).tolist()
    return [r[: r.index(stop_id) + 1] if stop_id in r else r for r in rows]
