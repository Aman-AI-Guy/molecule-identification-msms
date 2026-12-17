# SPDX-License-Identifier: MIT
"""Fit a small FPNet on synthetic isomers to exercise the optimizer and scoring path."""

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from msrank.models import FPNet, fp_loglik
from msrank.training import ranking_loss


def train(steps=30):
    torch.manual_seed(7)
    torch.set_num_threads(1)
    structures = ["CCOC", "CC(C)O", "CCCO"]
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=128)
    bits = torch.from_numpy(np.stack([
        generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in structures
    ])).float()
    # Rotate column order so that every row starts with its own positive.
    candidates = torch.stack([bits.roll(-i, dims=0) for i in range(len(bits))])
    mz = torch.tensor([[29.039, 45.034], [19.017, 43.054], [31.019, 43.053]])
    intensity = torch.tensor([[0.8, 1.0], [0.24, 1.0], [1.0, 0.22]])
    category = torch.zeros(3, dtype=torch.long)
    spectra = (
        mz, intensity, torch.full((3,), 61.06479), category, category,
        torch.ones_like(category), torch.tensor([[0.0, 1.0]] * 3),
    )
    model = FPNet(n_inst=1, nbits=128, d=32, layers=1, heads=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    model.train()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = ranking_loss(model(*spectra), candidates)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if step in (0, steps - 1):
            print(f"Step {step + 1:2d} | loss {loss.item():.4f}")

    model.eval()
    with torch.inference_mode():
        scores = fp_loglik(model(*spectra), bits)
        matches = (scores.argmax(1) == torch.arange(len(bits))).sum().item()
    print(f"Training set top-1 matches {matches}/{len(bits)} (synthetic, no held-out evaluation)")
    return scores


if __name__ == "__main__":
    train()
