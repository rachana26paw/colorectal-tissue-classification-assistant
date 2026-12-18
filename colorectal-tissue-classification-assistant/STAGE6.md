# Stage 6 — Model Integration (ColoVision Website Backend)

## What Stage 6 does

Integrates all three trained models into the website backend:

1. **Path Foundation + Logistic Regression** (embedding_classifier)
2. **Custom CNN** (cnn)
3. **ConvNeXt-Tiny** (cnn)

Along with:
- Model weights from `experiments/models/<name>/v001/`
- Preprocessing files (`preprocess.json`, `class_names.json`)
- Anomaly detector (`anomaly/detector.npz`, `anomaly/thresholds.json`)
- Evaluation results (`metrics_val.json`, `metrics_test.json`)
- Tissue knowledge cards (`src/knowledge/tissue_knowledge.json`)
- Report generator (`src/report/generator.py`)

## Step 1: Extract trained models from Kaggle

After training each model on Kaggle, download the model folder from the Kaggle Output tab:

| Phase | Kaggle Output Path | Local Destination |
|-------|-------------------|-------------------|
| 2 | `colovision_phase2/registry/path-foundation-logistic-regression/v001/` | `experiments/models/path-foundation-logistic-regression/v001/` |
| 3 | `colovision_phase3/full/registry/custom-cnn/v001/` | `experiments/models/custom-cnn/v001/` |
| 4 | `colovision_phase4/full/registry/convnext-tiny/v001/` | `experiments/models/convnext-tiny/v001/` |

Then run the extraction script:

```powershell
# From the repo root
python tools/extract_kaggle_models.py --downloads-folder C:\path\to\kaggle\downloads
```

Or manually copy each `v001/` folder into `experiments/models/<name>/v001/`.

### Expected folder structure after extraction

```
experiments/models/
├── path-foundation-logistic-regression/
│   └── v001/
│       ├── weights.joblib
│       ├── embedding_model/          ← Path Foundation SavedModel (TFSMLayer)
│       ├── metadata.json
│       ├── metrics_val.json
│       ├── class_names.json
│       └── preprocess.json
├── custom-cnn/
│   └── v001/
│       ├── weights.pt
│       ├── metadata.json
│       ├── metrics_val.json
│       ├── class_names.json
│       └── preprocess.json
└── convnext-tiny/
    └── v001/
        ├── weights.pt
        ├── metadata.json
        ├── metrics_test.json         ← Phase 4 final eval results
        ├── class_names.json
        └── preprocess.json
```

> **Note:** `experiments/` is gitignored — model weights are NOT committed to git.

## Step 2: (Optional) Run Phase 4 final test evaluation

If you have the test embeddings and want test-set metrics:

```powershell
python -m src.eval.eval_test --confirm-final --data_root dataset --registry_root experiments/models --embeddings_dir embeddings --output_dir experiments/phase4
```

This adds `metrics_test.json` to each model version.

## Step 3: Start the backend API

```powershell
# Activate virtual environment
.venv\Scripts\Activate.ps1

# Install backend dependencies
pip install -r backend/requirements.txt

# Start the API
cd backend
python main.py
# Or with uvicorn directly:
# uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

API will be at `http://localhost:8000`.

## Step 4: Open the frontend

Open `frontend/index.html` in your browser. It connects to `http://localhost:8000`.

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `GET /` | GET | API info + disclaimer |
| `GET /models` | GET | List all registered models with metrics |
| `POST /analyze` | POST | Upload image + model → prediction, anomaly, knowledge, report |
| `GET /runs` | GET | List saved analysis runs |
| `GET /runs/{id}` | GET | Get a saved run |
| `DELETE /runs/{id}` | DELETE | Delete a saved run |
| `POST /compare` | POST | Same image on multiple models → side-by-side comparison |
| `GET /knowledge/{code}` | GET | Tissue knowledge entry for a class code |
| `GET /knowledge` | GET | All tissue knowledge entries |
| `GET /health` | GET | Health check |

## Stage 6 Checklist

- [ ] All 3 model folders extracted to `experiments/models/<name>/v001/`
- [ ] Backend starts without errors (`python backend/main.py`)
- [ ] `GET /models` returns all 3 models
- [ ] `POST /analyze` works with each model type
- [ ] Anomaly detection works for Path Foundation model
- [ ] Grad-CAM works for CNN models (Custom CNN, ConvNeXt-Tiny)
- [ ] Knowledge cards display for all 9 classes
- [ ] Report generation produces text report
- [ ] Saved runs persist to `experiments/runs/`
- [ ] Compare page shows agreement/disagreement across models

## Next: Stage 7 (End-to-End Testing)

- Verify predictions on known test images
- Check anomaly detection flags unusual patches
- Full website workflow: upload → analyze → compare → history → delete
- Push to `main` branch