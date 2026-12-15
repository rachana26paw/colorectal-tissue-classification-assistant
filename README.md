# ColoVision

ColoVision is a research prototype for classifying colorectal histology image patches and highlighting unusual patterns. It is not a diagnostic tool and must not be used to diagnose or guide patient care.

## Folder map

- `data/` and `dataset/` — local raw datasets; ignored by Git. The canonical
  preprocessed dataset and splits are stored in Google Drive.
- `src/` — active data, model, anomaly, evaluation, and registry modules.
- `notebooks/` — active hosted-runtime workflows, including Phase 2 embeddings.
- `tests/` — automated CPU tests.
- `legacy/` — superseded split files, generators, scripts, and notebooks; do not
  use them for current runs.
- `embeddings/`, `experiments/`, and `checkpoints/` — generated outputs; ignored
  by Git.
- [`STATUS.md`](STATUS.md) — task progress, blockers, and next action.

## Setup

Use separate environments for PyTorch analysis and TensorFlow embeddings. Do not
install both requirement sets into the same environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements_torch.txt
```

For Path Foundation embedding work, use a separate environment with
`requirements_embed.txt` (the Colab notebook handles its hosted environment).

Obtain the datasets from the sources described in `PROJECT.md`. Do not commit raw data, embeddings, weights, or credentials.

## Tests

```powershell
python -m pytest
```
