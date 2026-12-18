# Project status

Next action: run Phase 2 embeddings in Google Colab using [colab_phase2_embeddings.ipynb](notebooks/colab_phase2_embeddings.ipynb).

## Phase 1 — complete

- [x] Phase 1 Colab run completed (user-confirmed); canonical preprocessed data and split CSVs are in the Drive folder `ColoVision_Preprocessed_Dataset/`.
- [x] Canonical split sizes are 80,000 train, 20,000 validation, and 7,180 test, as supplied by the project owner.
- [x] Canonical class order and `file_path`-relative-to-dataset-root format are fixed.
- [x] Color decision: do not apply stain normalization; retain mild color jitter for CNN training.
- [x] Known limitation recorded: NCT has no patient IDs, so validation metrics may be optimistic.

Phase 1 results are not locally reproduced or independently inspected in this workspace; the completion status records the owner's Colab run and dataset description.

## Phase 2 — in progress

- [x] Shared dataset transforms, deterministic common subsets, perturbations, metrics, and model registry code prepared.
- [x] Path Foundation loader and Colab embedding notebook prepared. Official model-card facts are recorded in the notebook.
- [x] Validation-only linear probe, anomaly detector/calibration code, and CPU tests prepared.
- [ ] CPU pytest suite not run in this workspace; run it locally before embedding analysis.
- [ ] Run the Colab embedding notebook. It produces train, validation, test, and perturbed validation embedding archives. The notebook must not load or score the test archive.
- [ ] Run the local CPU pytest suite and linear-probe/calibration commands after downloading the embeddings.
- [ ] Review the generated validation metrics and anomaly report.

## Phase 3 — code prepared

- [x] Custom CNN module and Colab debug/full notebook prepared.
- [x] Mixed-precision training, resume, early stopping, checkpoints, and registry export code prepared.
- [ ] No training run or validation result has been generated locally.

## Phase 4 — code prepared

- [x] ConvNeXt-Tiny, Grad-CAM, registered-model test evaluation, calibration, robustness, and Colab notebook prepared.
- [ ] Test-set evaluation not run; it requires `--confirm-final`.
- [ ] No Phase 4 metrics or results have been invented or saved.

## Test-set isolation

Only the Phase 2 embedding notebook may read `splits/test.csv` from the canonical
dataset root to create test embeddings. Probe training/tuning, anomaly
calibration, and robustness analysis consume train, validation, and
`val_robust` archives only. Do not load or score test embeddings before Phase 4.

## Next run

1. Follow the Colab steps at the end of the Phase 2 notebook.
2. Download `embeddings.zip` from the notebook output and extract it to the repository's `embeddings/` directory.
3. Run the exact pytest and probe/calibration commands provided after the implementation.

## Repository layout

- Active code is organized under `src/data/`, `src/models/`, `src/anomaly/`,
  `src/eval/`, and `src/registry/`.
- `notebooks/colab_phase2_embeddings.ipynb` is the active hosted-runtime
  notebook; tests are under `tests/`.
- Superseded local splits, Phase 1 generators, download scripts, and notebooks
  are preserved under `legacy/` and must not be used by active workflows.
- Local datasets, embeddings, experiment outputs, checkpoints, and archives are
  ignored by Git.
