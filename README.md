# Molecule identification from tandem mass spectra

Can a list of fragment masses distinguish two molecules with the same formula? This project ranks candidate structures for an unknown molecule using precursor mass, neural fingerprint predictions and agreement between observed and predicted fragments.

The original pipeline competed in [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra). The best selected entry scored **0.349 MRR@25 on the private leaderboard**. This repository extracts the core algorithms from that entry, v36. Both examples run locally on CPU with synthetic inputs.

## Try it

Tested with Python 3.12 on Linux. Run these commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m examples.demo
```

The example starts with a protonated ion at m/z 61.06479. The mass filter keeps three C₃H₈O isomers and rejects ethanol. The initial scores favor an ether. A fragment near m/z 31 in the synthetic spectrum shifts the top prediction to propan-1-ol.

| Candidate | SMILES | Initial rank | Fragment similarity | Final rank |
|---|---|---:|---:|---:|
| Propan-1-ol | `CCCO` | 3 | 0.999 | 1 |
| Propan-2-ol | `CC(C)O` | 2 | 0.671 | 2 |
| Methoxyethane | `CCOC` | 1 | 0.000 | 3 |

The [example](examples/demo.py) supplies invented spectra and fingerprint scores so you can change a peak or remove a prediction and inspect the effect. The separate [training example](examples/train.py) fits a small transformer on three synthetic spectra. Its training accuracy checks the code path only.

```bash
python -m examples.train
python -m unittest discover -s tests -v
```

## How the competition pipeline worked

1. [Retrieve candidates](msrank/chemistry.py) within 10 parts per million of the estimated neutral mass. The full search covered the training library, COCONUT and a 99.1 million structure PubChem index.
2. [Predict fingerprints](msrank/models.py) and score the agreement between each spectrum and candidate structure. The [training objectives](msrank/training.py) use other structures of similar mass as negatives.
3. [Rank candidates](msrank/ranking.py) using neural scores, spectral library matches, related structures and database membership. A second transformer pools multiple spectra of one molecule and rescores the top 250 candidates.
4. [Compare fragments](msrank/spectra.py) for the top 25 candidates. The original run used ICEBERG, GLACIER and a fine-tuned GLACIER model to predict spectra. The local code takes those predictions as inputs.
5. [Generate additional candidates](msrank/edits.py) using 52 structure edits. Up to seven positions in the final list can go to structures absent from the catalogue.

## Results and scope

The two selected entries scored 0.289 and 0.349 on the private split. The later entry added predicted fragment spectra to the ranking. The [results](docs/results.md) explain what changed and why the execution time fell from 136 to 63 minutes.

The local examples cover retrieval, model training and ranking. Replaying the leaderboard submission requires private inputs, historical database snapshots, trained weights and the original inference environment. This repository contains none of those assets. See the [method and reproduction limits](docs/method.md) and [source acknowledgments](NOTICE.md).

The project code is available under the [MIT license](LICENSE).
