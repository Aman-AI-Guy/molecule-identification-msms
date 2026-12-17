# SPDX-License-Identifier: MIT
"""Rank candidates using the fixed coefficients of the v36 entry."""

from dataclasses import dataclass
from statistics import mean

from .chemistry import metric_key

GENERATION_SLOTS = (6, 9, 12, 15, 18, 21, 24)


@dataclass(frozen=True)
class Candidate:
    smiles: str
    fingerprint: float = 0.0
    analog: float = 0.0
    neural: float = 0.0
    natural_product_logit: float = 0.0
    in_coconut: bool = False
    not_pubchem_only: bool = False
    library: float = 0.0
    m2: float = 0.0


def shortlist(rows):
    """Return all rows in score order, before forward spectrum reranking."""
    if not rows:
        return []
    best = max(rows, key=lambda row: row.library)
    winner = metric_key(best.smiles) if best.library >= 0.8 else None
    scores = []
    for row in rows:
        score = (
            row.fingerprint + 1024 * row.analog + 4 * row.neural
            + 12 * row.natural_product_logit + 150 * row.in_coconut
            + 75 * row.not_pubchem_only
        )
        if row.library >= 0.8 and metric_key(row.smiles) == winner:
            score += 250 * row.library
        scores.append(score)

    order = sorted(range(len(rows)), key=scores.__getitem__, reverse=True)
    for i in order[:250]:
        scores[i] += 256 * rows[i].m2
    # Stable ties follow the input order across both ranking stages.
    order = sorted(range(len(rows)), key=scores.__getitem__, reverse=True)
    return [(rows[i].smiles, scores[i]) for i in order]


def rank(rows, votes=(), generated=()):
    """Average full spectrum votes, reserve seven slots for novel candidates and deduplicate."""
    scored = shortlist(rows)
    complete = [v for v in votes if all(s in v for s, _ in scored[:25])]
    if complete:
        for i, (s, score) in enumerate(scored[:25]):
            scored[i] = (s, score + 3072 * mean(v[s] for v in complete))
        scored.sort(key=lambda pair: pair[1], reverse=True)

    database = (s for s, _ in scored)
    products = iter(generated)
    seen, result = set(), []
    for slot in range(1, 26):
        choice = None
        if slot in GENERATION_SLOTS:
            choice = next((s for s in products if metric_key(s) not in seen), None)
        if choice is None:
            choice = next((s for s in database if metric_key(s) not in seen), None)
        if choice is None:
            break
        seen.add(metric_key(choice))
        result.append(choice)
    return result


def reciprocal_rank(truth, ranking):
    key = metric_key(truth)
    for position, smiles in enumerate(ranking[:25], start=1):
        if metric_key(smiles) == key:
            return 1 / position
    return 0.0


def mrr_at_25(cases):
    """Average (truth SMILES, ranked SMILES) cases, including empty predictions."""
    return mean(reciprocal_rank(truth, ranking) for truth, ranking in cases)
