# Sources and terms of use

## PAIRank

Bowei Wu, Changzhi Jiang and Xiangrong Liu. *PAIRank: A Model-Agnostic
Reliability Plug-in for Protein–Ligand Binding Affinity Prediction*.
The PAIRank study provides the risk-ranking experiments, derived features,
trained heads, archived predictions and evaluation workflow. This notice
does not assign a new license to original PAIRank materials or replace
any third-party terms.

## eMOSAIC, TrustAffinity and ChEMBL

- Badkul et al. [Multimodal out-of-distribution individual uncertainty
  quantification enhances binding affinity prediction for polypharmacology](https://doi.org/10.1038/s42256-025-01151-2).
- [eMOSAIC source code](https://github.com/XieResearchGroup/eMOSAIC)
  and [Code Ocean capsule, version 1](https://codeocean.com/capsule/2486685/tree/v1).
  The frozen TrustAffinity checkpoints correspond to the upstream models.
  The eMOSAIC-derived code has been adapted for configurable data locations,
  joint embedding extraction, distance computation and PAIRank scoring.
  The [upstream license](licenses/eMOSAIC.txt) is CC BY-NC 4.0.
- [Predefined ChEMBL partitions](https://doi.org/10.5281/zenodo.17409086)
  by Badkul and co-authors. The Zenodo record lists
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
  Use the original scaffold archive for the input tables. This repository
  contains derived results and example features, not a mirror of that archive.
  See also [ChEMBL](https://www.ebi.ac.uk/chembl/) for the original database.

## BindingDB

Liu et al. [BindingDB in 2024: a FAIR knowledgebase of protein-small
molecule binding data](https://doi.org/10.1093/nar/gkae1075).
The processed external set is derived from the July 2026 BindingDB patent
and article records. [BindingDB](https://www.bindingdb.org/) makes its own
curated data available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
For PAIRank, records were filtered by date, measurement and target criteria,
checked for overlap, deduplicated and reformatted. Source identifiers are
retained. See the [dataset notes](README.md#bindingdb) for label conversion
and model-specific exclusions.

## Other materials

[BACPI](https://doi.org/10.1093/bioinformatics/btac035),
[MGraphDTA](https://doi.org/10.1039/D1SC05180F) and
[MMSG-DTA](https://doi.org/10.1021/acs.jcim.4c01828) refer to the published
base predictors. The optional archive contains checkpoints for the PAIRank study,
not a distribution of their complete training repositories. Paths in saved
configuration files and the BACPI vocabulary references have been made
relative for portability. Model parameter values have not been changed.
Third-party models, software and datasets remain subject to their own terms.
