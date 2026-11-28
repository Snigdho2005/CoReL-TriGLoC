# CoReL-TriGLoC

Convex-Weighted Longitudinal MRI Generation and Global-Local-Clinical Fusion for Next-Visit Alzheimer's Disease Stage Prediction | ICMLDE 2026

Maintainer: Snigdhajyoti Rakshit (@Snigdho2005)

## Overview

The research framework combines a 3D skip-connected longitudinal MRI generator, global/local/clinical feature fusion, and probability averaging across three classifiers for next-visit CN/MCI/AD prediction.

## Implementation status

This repository currently contains curated architecture, loss and inference components extracted from the original development notebooks. It is a partial research code release, not a verified reproduction of the camera-ready experiments.

| File | Purpose |
| --- | --- |
| src/models.py | Generator, historical conditional discriminator and triple-path classifier |
| src/losses.py | Convex L1/adversarial loss, KL comparison and weighted focal loss |
| src/inference.py | MRI preprocessing, fixed local crop and three-model ensemble inference |
| docs/provenance.md | Source notebooks, limitations and data access |

Install dependencies with `python -m pip install -r requirements.txt`. Inference requires compatible checkpoints and an eight-feature clinical tensor aligned to the current MRI visit. These are not bundled. No executable end-to-end reproduction or clinical deployment is claimed.

## Paper-reported results

| Cohort | Pairs | Accuracy | Macro F1 | Ordinal MAE |
| --- | ---: | ---: | ---: | ---: |
| ADNI (within-study task transfer) | 477 | 77.2% | 0.773 | 0.228 |
| OASIS-3 (external frozen-model evaluation) | 345 | 74.2% | 0.741 | 0.258 |

These are reported in the camera-ready manuscript, not independently reproduced by the current repository. The final paper reports reconstruction weight 0.40; historical training code used 0.99. See [provenance](docs/provenance.md) for unresolved implementation differences.

## Data and citation

ADNI and OASIS-3 require appropriate access and adherence to their data use agreements. No patient data or checkpoints are included.

Paper: Abhijit Mitra, Snigdhajyoti Rakshit, Jayanta Paul, and Jaya Sil. *CoReL-TriGLoC: Convex-Weighted Longitudinal MRI Generation and Global-Local-Clinical Fusion for Next-Visit Alzheimer's Disease Stage Prediction*. 5th International Conference on Machine Learning and Data Engineering (camera-ready manuscript). Mitra and Rakshit contributed equally.

Research use only; not intended for clinical decision-making. Redistribution license pending review.
