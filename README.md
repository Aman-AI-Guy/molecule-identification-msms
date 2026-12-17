# Molecule identification from tandem mass spectra

Two molecules can have the same mass and different structures. This Python pipeline uses the fragments measured by tandem mass spectrometry (MS/MS) to tell them apart. It combines PyTorch transformers with RDKit structure search to rank 25 candidates for each unknown molecule.

## Engineering results

The [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) training library contained **2,539,608 spectra from 275,810 molecular structures**. To prevent data leakage, the pipeline kept all spectra for each molecule together when splitting the library into training and validation sets.

- The pipeline searched **99.1 million PubChem entries** using a mass index to find candidates within 10 parts per million of the estimated neutral mass. It also searched the training library and COCONUT.
- Mean reciprocal rank at 25 (MRR@25) rose from **0.289 in v29 to 0.349 in v36** on the private leaderboard. The later entry compared observed fragments with predictions from three models.
- Reusing four decisions from v33 let v36 skip the validation pass. This **cut total runtime by 54%**, from 136 to 63 minutes on a Tesla T4. Both runs produced byte-identical prediction files.

## Architecture

![Mass retrieval and neural scoring narrow the search to 250 candidates, then 25. Structure edits can supply up to seven of the final 25 guesses.](docs/architecture.svg)

The [fingerprint model](msrank/models.py) learns to distinguish a molecule from [alternatives of similar mass](msrank/training.py). The [ranker](msrank/ranking.py) combines its predictions with spectral library matches and evidence from related structures. A second transformer pools multiple spectra of one molecule to rescore the top 250 candidates.

For the top 25, [fragment matching](msrank/spectra.py) compares measured peaks with predictions from ICEBERG, GLACIER and a fine-tuned GLACIER model. To cover molecules missing from the [catalogue search](msrank/chemistry.py), the pipeline also applies [52 structure edits](msrank/edits.py) to known molecules and checks the mass of each product.

## Try it on CPU

The examples use synthetic data and require no Kaggle account or pretrained weights. Run these commands from the repository root with Python 3.12 on Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m examples.demo
```

In the [demo](examples/demo.py), three molecules with the formula C₃H₈O pass the mass filter. A strong fragment peak near m/z 31 helps move propan-1-ol from third place to first.

| Candidate | SMILES | Initial rank | Fragment similarity | Final rank |
|---|---|---:|---:|---:|
| Propan-1-ol | `CCCO` | 3 | 0.999 | 1 |
| Propan-2-ol | `CC(C)O` | 2 | 0.671 | 2 |
| Methoxyethane | `CCOC` | 1 | 0.000 | 3 |

The [training example](examples/train.py) fits a small transformer on three synthetic spectra. It scores those same spectra to check that training works.

```bash
python -m examples.train
python -m unittest discover -s tests -v
```

## Reproduction limits

This repository contains the core algorithms from v36, the highest-scoring selected entry. The demo supplies synthetic fingerprint scores and predicted spectra. Replaying the competition run requires private data, historical database snapshots, trained weights and the original inference environment.

[Competition results](docs/results.md) · [Method and assumptions](docs/method.md) · [Sources and acknowledgments](NOTICE.md) · [MIT license](LICENSE)
