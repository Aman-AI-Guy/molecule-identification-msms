# Sources and acknowledgments

The [MIT license](LICENSE) covers the project code. The repository includes no competition records, pretrained weights, external databases or third-party model source trees.

The historical competition entry used these resources.

- Enveda Therapeutics and Kaggle, [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra). The [competition rules](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/rules) govern access to the competition data.
- Chandrasekhar et al., [COCONUT 2.0](https://doi.org/10.1093/nar/gkae1063), Nucleic Acids Research, 2025. The October 2026 release was dedicated to the public domain under CC0.
- National Center for Biotechnology Information, [PubChem](https://pubchem.ncbi.nlm.nih.gov/). The competition index used the CID mass and SMILES files retrieved on 20 November 2026.
- Coley Group, [ms-pred](https://github.com/coleygroup/ms-pred), for ICEBERG and GLACIER. The original pipeline also used a GLACIER checkpoint fine-tuned on competition training spectra. The upstream models used [MassSpecGym](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym).
- The examples use [RDKit](https://www.rdkit.org/), [NumPy](https://numpy.org/) and [PyTorch](https://pytorch.org/) as separately installed dependencies. Their respective licenses apply.
