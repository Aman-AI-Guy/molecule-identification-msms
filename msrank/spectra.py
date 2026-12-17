# SPDX-License-Identifier: MIT
"""Entropy similarity between observed and predicted fragment spectra."""

import numpy as np

TOL = 0.01
ADDUCT_MODEL_WEIGHTS = {             # adducts not listed here use glacier_ft alone
    "[M+H]+": (("glacier_ft", 0.80), ("glacier", 0.10), ("iceberg", 0.10)),
    "[M+Na]+": (("glacier_ft", 0.50), ("iceberg", 0.50)),
}


def prepare_peaks(mz, intensity, precursor):
    mz = np.asarray(mz, dtype=np.float32)
    intensity = np.asarray(intensity, dtype=np.float32)
    if mz.ndim != 1 or mz.shape != intensity.shape:
        raise ValueError("Peak arrays must have matching lengths")
    valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0) & (mz <= precursor + 2.0)
    mz, intensity = mz[valid], intensity[valid]
    if len(mz):
        keep = np.flatnonzero(intensity >= 0.001 * intensity.max())
        keep = keep[np.argsort(-intensity[keep], kind="stable")[:64]]
        keep = keep[mz[keep] < precursor - 0.02]
        keep = keep[np.argsort(mz[keep], kind="stable")]
        mz, intensity = mz[keep], intensity[keep]
    return mz, intensity


def weighted_intensity(intensity):
    p = intensity.astype(np.float64)
    p /= p.sum()
    h = -np.dot(p, np.log(p))
    if h < 3:
        p = p ** (0.25 + 0.25 * h)
        p /= p.sum()
    return p


def entropy_similarity(mz1, a, mz2, b):
    """Greedy one-to-one peak matching on entropy-weighted intensities."""
    if not len(mz1) or not len(mz2):
        return 0.0
    i, j = np.nonzero(np.abs(mz1.astype(float)[:, None] - mz2.astype(float)) <= TOL)
    if not len(i):
        return 0.0
    x, y = a[i], b[j]
    s = x + y
    edges = (s * np.log(s) - x * np.log(x) - y * np.log(y)) / np.log(4.0)
    used_i, used_j = set(), set()
    value = 0.0
    for k in np.argsort(-edges):
        if i[k] not in used_i and j[k] not in used_j:
            used_i.add(i[k])
            used_j.add(j[k])
            value += edges[k]
    return float(np.clip(value, 0, 1))


def forward_vote(observed, precursor, adduct, predictions, shortlist):
    """Return one vote per SMILES. Only models covering the whole shortlist can vote.

    The observed spectrum and every prediction are (m/z, intensity) arrays.
    Predictions are indexed first by model name and then by SMILES.
    """
    mz, intensity = prepare_peaks(*observed, precursor)
    if not len(mz) or not shortlist:
        return {}
    a = weighted_intensity(intensity)
    weights = ADDUCT_MODEL_WEIGHTS.get(adduct, (("glacier_ft", 1.0),))
    votes, used = [], []
    for model, weight in weights:
        spectra = predictions.get(model, {})
        if any(spectra.get(s) is None for s in shortlist):
            continue
        scores = []
        for s in shortlist:
            other, signal = prepare_peaks(*spectra[s], precursor)
            score = entropy_similarity(mz, a, other, weighted_intensity(signal)) if len(other) else 0
            scores.append(score)
        votes.append(scores)
        used.append(weight)
    if not votes:
        return {}
    return dict(zip(shortlist, np.average(votes, axis=0, weights=used)))
