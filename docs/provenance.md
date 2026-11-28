# Implementation status

This is a curated, partial implementation extracted from original research notebooks. It is not a verified reproduction of the final paper.

- Generator and conditional discriminator: adni-gan-2-a-4.ipynb.
- Triple-path classifier and preprocessing/ensemble primitives: TriplePath-Clinical-Alpha-GAN.ipynb.
- Weighted focal loss: adni-research-cnn.ipynb.
- KL reconstruction comparison: adni-gan-3-2.ipynb.
- The original convex GAN uses reconstruction weight 0.99; the final paper reports 0.40. The reusable loss accepts the weight explicitly; this does not establish checkpoint provenance.
- Historical inference selected the earliest clinical visit for each subject. That loop was excluded. The supplied inference helper requires current-visit clinical features from the caller.
- The historical discriminator is conditional; its exact equivalence to the final paper's formulation has not been verified.
- Full training orchestration, final temporal alignment, subject overlap audit, bootstrap, final checkpoints and OASIS-3 evaluation are not yet verified or included. No performance reproduction is claimed.
- Notebook outputs, credentials, patient identifiers and restricted datasets are excluded.

## Data access
Apply for ADNI access at https://adni.loni.usc.edu/ and OASIS-3 access at https://sites.wustl.edu/oasisbrains/. Obtain and store data locally under applicable data use agreements. Do not commit patient-level data or derived restricted artifacts.
