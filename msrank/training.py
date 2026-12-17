# SPDX-License-Identifier: MIT
"""Training objectives for same-mass candidate sets, with the true structure in column zero."""

import torch
from torch.nn import functional as F


def ranking_loss(logits, bits, pair_scores=None):
    """Combine candidate cross-entropy with an auxiliary fingerprint loss.

    logits has shape [batch, bits], bits has shape [batch, candidates, bits].
    Pass CandidateScorer outputs for the second-stage objective.
    """
    if bits.ndim != 3 or bits.size(1) < 2 or bits[:, 0].shape != logits.shape:
        raise ValueError("Provide a positive and at least one negative fingerprint per query")
    bits = bits.float()
    if pair_scores is None:
        # The query-specific constant in Bernoulli log likelihood cancels in softmax.
        pair_scores = (bits * logits[:, None].float()).sum(-1) / 32
        weight = 50
    else:
        if pair_scores.shape != bits.shape[:2]:
            raise ValueError("Each candidate needs one pair score")
        weight = 10
    labels = torch.zeros(len(bits), device=bits.device, dtype=torch.long)
    bce = F.binary_cross_entropy_with_logits(logits.float(), bits[:, 0])
    return F.cross_entropy(pair_scores, labels) + weight * bce
