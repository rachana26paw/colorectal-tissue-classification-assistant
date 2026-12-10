# ColoVision

ColoVision is a research prototype for classifying colorectal histology image patches and highlighting unusual patterns. It is not a diagnostic tool and must not be used to diagnose or guide patient care.

## Folder map

- `data/` — raw datasets; not tracked by Git.
- `splits/` — fixed train, validation, and test CSV files.
- `src/` — data, model, anomaly, and supporting modules.
- `scripts/` — command-line workflows.
- `notebooks/` — exploration and hosted-runtime instructions.
- `experiments/` — saved reports, metrics, and figures.
- `tests/` — automated tests.
- [`STATUS.md`](STATUS.md) — task progress, blockers, and next action.

## Setup

Use Python 3.10+ and install the core dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Obtain the datasets from the sources described in `PROJECT.md`. Do not commit raw data, embeddings, weights, or credentials.

## Tests

```powershell
python -m pytest
```
