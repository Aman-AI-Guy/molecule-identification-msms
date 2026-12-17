# SPDX-License-Identifier: MIT
import unittest

import torch
from torch.nn import functional as F

from msrank.models import CandidateScorer, M2, fp_loglik, structure_features
from msrank.training import ranking_loss


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_fingerprint_likelihood(self):
        logits = torch.tensor([[2.0, -3.0]])
        bits = torch.eye(2)
        expected = -F.binary_cross_entropy_with_logits(
            logits.expand_as(bits), bits, reduction="none"
        ).sum(1)
        torch.testing.assert_close(fp_loglik(logits, bits)[0], expected)

    def test_training_objectives(self):
        model = CandidateScorer(dict(n_inst=1, nbits=8, d=16, layers=1, heads=2))
        category = torch.zeros(2, dtype=torch.long)
        spectra = (torch.rand(2, 4), torch.rand(2, 4), torch.ones(2),
                   category, category, category, torch.zeros(2, 2))
        bits = torch.randint(0, 2, (2, 3, 8)).float()
        scores, logits = model(spectra, bits)
        loss = ranking_loss(logits, bits, scores) + ranking_loss(logits, bits)
        loss.backward()
        for parameter in model.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
        with self.assertRaises(ValueError):
            ranking_loss(logits, bits[:, :1])

    def test_multi_spectrum_pooling(self):
        model = M2(1, width=16, layers=1, embedding=8, heads=2, hidden=32).eval()
        vectors = model.encode_spectra(
            torch.rand(2, 3, 2), torch.zeros(2, 3, dtype=torch.long), torch.ones(2, 3)
        )
        queries = model.pool_spectra(vectors, torch.tensor([[0, 1, -1], [1, 0, -1]]))
        torch.testing.assert_close(queries[0], queries[1])
        features = torch.from_numpy(structure_features("CCO")).unsqueeze(0)
        cosine = queries @ model.encode_structure(features).T
        self.assertTrue((cosine.abs() <= 1).all())
        with self.assertRaises(ValueError):
            model.pool_spectra(vectors, torch.tensor([[-1]]))
