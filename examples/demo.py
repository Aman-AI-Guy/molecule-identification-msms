# SPDX-License-Identifier: MIT
"""A deliberately ambiguous synthetic query. No competition spectra or model weights."""

from msrank.chemistry import MassIndex, neutral_mass
from msrank.ranking import Candidate, rank, reciprocal_rank, shortlist
from msrank.spectra import forward_vote


def demo():
    # The first three molecules share the formula C3H8O. Ethanol is outside the window.
    index = MassIndex(["COCC", "CC(C)O", "CCCO", "CCO"])
    precursor, adduct = 61.06479, "[M+H]+"
    observed = ([19.018, 31.018, 43.055, 61.065], [9, 100, 26, 6])
    predictions = {
        "glacier_ft": {
            "CCOC": ([29.039, 45.034], [80, 100]),
            "CC(C)O": ([19.017, 43.054], [24, 100]),
            "CCCO": ([19.018, 31.019, 43.053], [11, 100, 22]),
        }
    }

    # Invented fingerprint log likelihoods initially favor the ether.
    prior = {"CCOC": -510, "CC(C)O": -540, "CCCO": -560}
    rows = [Candidate(s, fingerprint=prior[s]) for s in index.retrieve([(precursor, adduct)])]
    top = [s for s, _ in shortlist(rows)[:25]]
    vote = forward_vote(observed, precursor, adduct, predictions, top)
    before, after = rank(rows), rank(rows, votes=[vote])

    print(f"Neutral mass {neutral_mass(precursor, adduct):.5f} Da | {len(rows)} candidates within 10 ppm")
    print("SMILES     Similarity    Initial rank    Final rank")
    for s in after:
        print(f"{s:<10} {vote[s]:>10.3f} {before.index(s)+1:>15} {after.index(s)+1:>13}")
    truth = "CCCO"
    print(f"Synthetic target {truth} | reciprocal rank {reciprocal_rank(truth, before):.3f}"
          f" -> {reciprocal_rank(truth, after):.3f}")
    return before, after


if __name__ == "__main__":
    demo()
