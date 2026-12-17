# SPDX-License-Identifier: MIT
import unittest

from msrank.chemistry import MassIndex, metric_key, neutral_mass
from msrank.edits import EDIT_MASS_SHIFT, generate
from msrank.ranking import Candidate, mrr_at_25, rank, reciprocal_rank, shortlist
from msrank.spectra import forward_vote, prepare_peaks


class ChemistryTests(unittest.TestCase):
    def test_isomers_and_duplicates(self):
        index = MassIndex(["CCO", "OCC", "COC", "CCC", "CCO.O"])
        rows = index.retrieve([(47.04914, "[M+H]+"), (45.03459, "[M-H]-")])
        self.assertEqual(rows, ["CCO", "COC"])
        self.assertEqual(index.window(1000), [])

    def test_charge_and_multimer(self):
        self.assertAlmostEqual(neutral_mass(51.007276, "[M+2H]2+"), 100, places=5)
        self.assertAlmostEqual(neutral_mass(222.98922, "[2M+Na]+"), 100, places=5)
        for label in ["[M+X]+", "[M+H]0+", "[0M+H]+"]:
            with self.assertRaises(ValueError):
                neutral_mass(100, label)

    def test_mass_edit(self):
        self.assertEqual(len(EDIT_MASS_SHIFT), 52)
        index = MassIndex(["C=C"])
        products = generate(index, 30.04695, lambda s: 0)
        self.assertEqual(products, ["CC"])
        self.assertEqual(generate(index, 30.04695, lambda s: 0, products), [])


class SpectrumTests(unittest.TestCase):
    def test_filter(self):
        mz, _ = prepare_peaks([10, 20, 30, 40, 50, 60], [1, 0, 0.0001, float("nan"), 1, 1], 50)
        self.assertEqual(mz.tolist(), [10])

    def test_partial_model_and_scaling(self):
        match = ([20], [3])
        miss = ([40], [1])
        predictions = {
            "glacier_ft": {"a": match, "b": miss},
            "glacier": {"a": miss},
            "iceberg": {"a": miss, "b": match},
        }
        votes = forward_vote(([20.005], [1]), 60, "[M+H]+", predictions, ["a", "b"])
        self.assertAlmostEqual(votes["a"], 8 / 9)
        self.assertAlmostEqual(votes["b"], 1 / 9)
        self.assertEqual(forward_vote(match, 60, "[M+H]+", {}, ["a"]), {})

    def test_one_to_one_matching(self):
        vote = forward_vote(([20, 20.002], [1, 1]), 60, "[M-H]-",
                            {"glacier_ft": {"a": ([20], [1])}}, ["a"])
        self.assertGreater(vote["a"], 0)
        self.assertLess(vote["a"], 1)


class RankingTests(unittest.TestCase):
    def test_library_gate(self):
        rows = [Candidate("C", library=0.79), Candidate("CC", library=0.8)]
        self.assertEqual(shortlist(rows), [("CC", 200), ("C", 0)])
        self.assertEqual(shortlist(rows[:1]), [("C", 0)])

    def test_forward_and_missing_votes(self):
        rows = [Candidate("CCO", m2=0.5), Candidate("COC")]
        self.assertEqual(rank(rows, [{"COC": 1}]), ["CCO", "COC"])
        self.assertEqual(rank(rows, [{"CCO": 0.2, "COC": 0.5}]), ["COC", "CCO"])

    def test_generation_slots_and_limit(self):
        rows = [Candidate("C" * n) for n in range(1, 31)]
        result = rank(rows, generated=["C", "CO", "CCO"])
        self.assertEqual(len(result), 25)
        self.assertEqual((result[5], result[8], result[11]), ("CO", "CCO", "C" * 10))

    def test_metric(self):
        self.assertEqual(metric_key("C[C@H](O)F"), metric_key("C[C@@H](O)F"))
        self.assertEqual(rank([Candidate("CCO"), Candidate("OCC")]), ["CCO"])
        self.assertEqual(reciprocal_rank("CCO", ["C"] * 25 + ["CCO"]), 0)
        self.assertEqual(mrr_at_25([("CCO", ["COC", "OCC"]), ("CCC", [])]), 0.25)
