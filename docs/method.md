# How structures are ranked

A precursor ion constrains the neutral mass of a molecule. Two isomers can have the same exact mass but produce different fragments. The search therefore starts with the mass measurement and uses the fragment spectrum to distinguish the remaining candidates.

## Candidate search

For each acquisition, subtract the adduct shift from the precursor m/z. Multiply charged ions require charge and electron mass corrections. For a multimer, divide by the number of copies of the molecule. Take the median across acquisitions, then look up the inclusive ±10 ppm window in a sorted mass index.

The competition system merged training structures, COCONUT and PubChem in that order. It grouped candidates by canonical SMILES without stereochemistry and excluded disconnected structures. The local index accepts a small collection of SMILES and rejects unknown adducts. The competition run also had a polarity fallback.

## Learning to rank

The original training library held 2,539,608 spectra for 275,810 structures. To keep spectra of the same molecule on one side of the validation split, the training pipeline grouped structures by a standardized InChIKey prefix.

FPNet encodes each peak's mass, neutral loss and intensity. A separate token encodes the precursor and acquisition metadata. The transformer combines that token with the mean representation of valid peaks to predict 4,096 radius-2 Morgan fingerprint bits. The [toy training run](../examples/train.py) uses 128 bits and one transformer layer.

For a fixed query, the Bernoulli log likelihood of a candidate fingerprint differs from its dot product with the predicted logits by a constant. The fingerprint ranking loss divides that dot product by 32 before applying cross-entropy over mass-matched alternatives. A second model learns a comparison between spectrum and structure embeddings. Both objectives include binary cross-entropy on the true fingerprint.

## Scoring and reranking

The base score adds the fingerprint log likelihood to these inputs. The weights come from the competition pipeline and depend on its feature scales.

| Feature | Multiplier |
|---|---:|
| Similarity to a related structure, weighted by spectral similarity cubed | 1,024 |
| Learned pair score | 4 |
| Natural product classifier logit | 12 |
| COCONUT membership | 150 |
| Present in the training library or COCONUT | 75 |
| Best library match, for its structure key only and similarity at least 0.8 | 250 |

The M2 transformer uses attention to pool several spectra from one molecule. Its query embedding is compared with a structure embedding built from count fingerprints, MACCS keys and molecular descriptors. The top 250 base candidates receive 256 times this cosine similarity.

The next stage takes the first 25 rows before deduplication. For every acquisition, it compares observed and predicted fragment peaks within 0.010 Da. Each peak can match at most once. Higher entropy contributions take priority when several matches are possible.

| Adduct | Fine-tuned GLACIER | GLACIER | ICEBERG |
|---|---:|---:|---:|
| Protonated | 80% | 10% | 10% |
| Sodium | 50% | 0% | 50% |
| Other supported adducts | 100% | 0% | 0% |

A model must supply predictions for the whole shortlist to vote on that acquisition. The remaining weights are normalized. The mean vote across usable acquisitions contributes 3,072 times its value to the score. Without a complete vote, the ordering stays unchanged.

## Missing structures

For each edit, subtract its exact mass change from the target mass and search for plausible parents. Apply the edit to the best 40 parents per shift and check each product against the target mass. The product score adds 20 times the natural logarithm of one plus the number of distinct parents to its fingerprint score.

The original pipeline reserved positions 6, 9, 12, 15, 18, 21 and 24 for new structures. Unused positions went back to database candidates. This limited the best possible reciprocal rank of an identification found only by generation to 1/6.

## What you can reproduce

The examples use synthetic inputs. The local ranker accepts precomputed features, and the forward scorer accepts predicted peak arrays. The examples omit the full catalogue builders, analogue search index, pretrained model runtimes, private checkpoints and Kaggle orchestration. Short lists stay short when candidates run out. The competition code filled them from nearby library masses.

The original PubChem snapshot came from mutable files. A rebuild with a different snapshot can change both negative sampling and retrieval. The historical scores describe the submitted kernels, and the synthetic tests check the extracted algorithms independently.
