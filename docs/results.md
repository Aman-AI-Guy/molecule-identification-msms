# Competition results

The [CASMI 2026 leaderboard](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/leaderboard) used mean reciprocal rank at 25. For each query, a correct structure at rank 1 earns 1, at rank 2 earns 0.5, and outside the top 25 earns zero. The scorer compares the first 14 characters of the InChIKey after tautomer standardization.

| Entry | Selected | Public MRR@25 | Private MRR@25 |
|---|---|---:|---:|
| v29, database ranking with M2 and structure edits | Yes | 0.344 | 0.289 |
| v33, forward reranking with fine-tuned GLACIER | No | 0.408 | 0.349 |
| v36, same ranking with fixed validation decisions | Yes | 0.408 | 0.349 |

The selected entries differed by 0.060 on the private split. The public and private splits contain different molecules. Their scores alone cannot determine which model or feature caused the difference.

## Runtime

The v33 run evaluated 236 held-out molecules before scoring the test file. Its validation pass chose whether to use M2, forward reranking and structure generation with and without forward reranking. The v36 run reused those decisions and skipped the validation pass.

| Run | Total elapsed time on a Tesla T4 VM |
|---|---:|
| v33 | 8,180.5 seconds |
| v36 | 3,772 seconds |

Total elapsed time fell by 54%. The two saved prediction files had identical SHA-256 digests. This measures the cost of the full runs, including validation in v33. It does not measure a speedup of the neural networks.

## Local checks

The test suite checks mass windows, ion charge handling, spectral matching, fallback behavior, training gradients, permutation invariance of spectrum pooling, structure equivalence and reciprocal rank. The synthetic training example deliberately reuses its three training spectra for scoring, so it cannot estimate generalization.
