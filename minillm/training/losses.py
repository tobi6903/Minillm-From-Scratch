"""Language-model and DPO losses."""

import torch.nn.functional as F

from ..data.instruct import IGNORE


def lm_loss(logits, labels):
    return F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), ignore_index=IGNORE)


def sequence_logprob(logits, labels):
    """Summed log-probability of the scored (response) tokens, per row."""
    mask = labels != IGNORE
    logp = logits.float().log_softmax(-1)
    picked = logp.gather(-1, labels.clamp(min=0)[..., None])[..., 0]
    return (picked * mask).sum(-1)


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta):
    margin = (policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)
    return -F.logsigmoid(beta * margin).mean()
