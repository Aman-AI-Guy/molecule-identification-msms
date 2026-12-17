# SPDX-License-Identifier: MIT
"""Spectrum encoders and molecular scoring heads used in CASMI 2026."""

import math

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator as fp, rdMolDescriptors as desc
from torch import nn
from torch.nn import functional as F

from .chemistry import ADDUCTS


class Fourier(nn.Module):
    """Project mass through logarithmically spaced Fourier features."""

    def __init__(self, d, n=48):
        super().__init__()
        self.register_buffer("w", 2 * math.pi / torch.logspace(-2, 3, n))
        self.lin = nn.Linear(2 * n, d)

    def forward(self, x):
        a = x[..., None] * self.w
        return self.lin(torch.cat([a.sin(), a.cos()], -1))


class FPNet(nn.Module):
    """Map peak masses, neutral losses and acquisition metadata to fingerprint logits."""

    def __init__(self, n_inst, nbits, d, layers, heads):
        super().__init__()
        self.mz, self.loss, self.prec = Fourier(d), Fourier(d), Fourier(d)
        self.inten = nn.Linear(1, d)
        self.add = nn.Embedding(len(ADDUCTS) + 1, d)
        self.inst = nn.Embedding(n_inst + 1, d)
        self.pol = nn.Embedding(2, d)
        self.ce = nn.Linear(2, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 2048), nn.GELU(), nn.Dropout(0.1), nn.Linear(2048, nbits))

    def forward(self, mz, it, prec, add, inst, pol, ce):
        valid = it > 0
        tok = self.mz(mz) + self.loss((prec[:, None] - mz).clamp(min=0)) + self.inten(it.sqrt()[..., None])
        g = self.prec(prec) + self.add(add) + self.inst(inst) + self.pol(pol) + self.ce(ce)
        x = torch.cat([g[:, None], tok], 1)
        pad = torch.cat([torch.zeros_like(valid[:, :1]), ~valid], 1)
        h = self.enc(x, src_key_padding_mask=pad)
        v = valid[..., None].to(h.dtype)
        mean = (h[:, 1:] * v).sum(1) / v.sum(1).clamp(min=1)
        return self.head(torch.cat([h[:, 0], mean], -1))


def fp_loglik(logits, cand_bits):
    """sum_j f_j log p_j + (1-f_j) log(1-p_j); logits (B, nbits), cand_bits (C, nbits) -> (B, C)."""
    return F.logsigmoid(logits) @ cand_bits.T + F.logsigmoid(-logits) @ (1 - cand_bits).T


class CandidateScorer(nn.Module):
    """Project spectra and fingerprints into one space and learn a pairwise correction."""

    def __init__(self, backbone_cfg):
        super().__init__()
        self.backbone = FPNet(**backbone_cfg)
        nbits = backbone_cfg["nbits"]

        def projection():
            return nn.Sequential(
                nn.LayerNorm(nbits), nn.Linear(nbits, 512), nn.GELU(),
                nn.Dropout(0.1), nn.Linear(512, 256),
            )

        self.structure = projection()
        self.query = projection()
        self.query.load_state_dict(self.structure.state_dict())
        self.pair = nn.Sequential(nn.Linear(512, 128), nn.GELU(), nn.Linear(128, 1))
        self.log_temperature = nn.Parameter(torch.tensor(math.log(10.0)))

    def compare(self, query, candidate):
        query, candidate = torch.broadcast_tensors(query, candidate)
        product = query * candidate
        features = torch.cat([product, (query - candidate).abs()], dim=-1)
        cosine = self.log_temperature.exp().clamp(max=100) * product.sum(-1)
        return cosine + self.pair(features).squeeze(-1)

    def forward(self, spectra, bits):
        logits = self.backbone(*spectra)
        query = F.normalize(self.query(logits.sigmoid()), dim=-1)
        candidates = F.normalize(self.structure(bits), dim=-1)
        return self.compare(query[:, None], candidates), logits


ELEMENTS = (6, 7, 8, 9, 15, 16, 17, 35, 53)
STRUCT_DIM = 2048 + 512 + 167 + len(ELEMENTS) + 6
morgan = fp.GetMorganGenerator(radius=2, fpSize=2048)
feature_morgan = fp.GetMorganGenerator(
    radius=2, fpSize=512, atomInvariantsGenerator=fp.GetMorganFeatureAtomInvGen()
)


def structure_features(smiles):
    """Count fingerprints, MACCS keys, element counts and ring/bond descriptors for M2."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    atoms = [a.GetAtomicNum() for a in mol.GetAtoms()]
    counts = [atoms.count(a) for a in ELEMENTS]
    counts.extend([sum(a not in ELEMENTS and a != 1 for a in atoms),
                   sum(a.GetTotalNumHs() + (a.GetAtomicNum() == 1) for a in mol.GetAtoms()),
                   desc.CalcNumRings(mol), desc.CalcNumAromaticRings(mol),
                   sum(b.GetBondType() == Chem.BondType.DOUBLE for b in mol.GetBonds()),
                   sum(b.GetBondType() == Chem.BondType.TRIPLE for b in mol.GetBonds())])
    features = np.concatenate([morgan.GetCountFingerprintAsNumPy(mol),
                               feature_morgan.GetCountFingerprintAsNumPy(mol),
                               np.fromiter(MACCSkeys.GenMACCSKeys(mol), np.uint8, count=167), counts])
    return features.clip(0, 255).astype(np.uint8)


class M2(nn.Module):
    """Pool multiple spectra per query and compare them with structure embeddings."""

    def __init__(self, n_instrument, width=256, layers=4, embedding=256, heads=8, frequencies=32, hidden=1024):
        super().__init__()
        self.register_buffer('frequencies', 2 * math.pi / torch.logspace(-2, 3, frequencies))
        self.peaks = nn.Linear(4 * frequencies + 1, width)
        self.metadata = nn.Linear(2 * frequencies + 3, width)
        self.adduct = nn.Embedding(len(ADDUCTS) + 1, width)
        self.instrument = nn.Embedding(n_instrument + 1, width)
        self.polarity = nn.Embedding(3, width)
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout=.1, activation='gelu',
                                           batch_first=True, norm_first=True)
        self.spectra = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width),
                                             enable_nested_tensor=False)
        self.attention = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
        self.query = nn.Linear(width, embedding)
        self.structure = nn.Sequential(nn.Linear(STRUCT_DIM, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                       nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                       nn.Linear(hidden, embedding))

    def fourier(self, mass):
        angles = mass[..., None] * self.frequencies
        return torch.cat([angles.sin(), angles.cos()], dim=-1)

    def encode_spectra(self, peaks, categories, continuous):
        mz, intensity = peaks.unbind(-1)
        precursor = continuous[:, 0]
        loss = torch.where(precursor[:, None] > 0, precursor[:, None] - mz, 0)
        tokens = self.peaks(torch.cat([self.fourier(mz), self.fourier(loss),
                                       torch.log1p(99 * intensity)[..., None] / math.log(100)], dim=-1))
        meta = self.metadata(torch.cat([self.fourier(precursor), continuous / continuous.new_tensor([1000, 1, 1])], 1))
        meta = meta + self.adduct(categories[:, 0]) + self.instrument(categories[:, 1]) + self.polarity(categories[:, 2])
        padding = F.pad(intensity <= 0, (1, 0), value=False)
        return self.spectra(torch.cat([meta[:, None], tokens], dim=1), src_key_padding_mask=padding)[:, 0]

    def pool_spectra(self, spectra, slots):
        valid = slots >= 0
        if not valid.any(dim=1).all():
            raise ValueError("Each query needs at least one spectrum")
        vectors = spectra[slots.clamp(min=0)]
        logits = self.attention(vectors).squeeze(-1).float().masked_fill(~valid, -torch.inf)
        pooled = (vectors * logits.softmax(dim=1).to(vectors.dtype)[..., None]).sum(dim=1)
        return F.normalize(self.query(pooled).float(), dim=-1)

    def encode_structure(self, features):
        logged = torch.log1p(features.float())
        return F.normalize(self.structure(logged).float(), dim=-1)
