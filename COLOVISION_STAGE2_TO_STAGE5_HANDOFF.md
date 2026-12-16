# ColoVision — Stage 2 to Stage 5 Implementation & Stage 6 Handoff Report

**Project:** ColoVision — Colorectal Histopathology Image Analysis Platform  
**Branch:** `phase1_phase2`  
**Scope Completed:** Phase 5 Website Development — Stages 2, 3, 4, and 5  
**Next Phase:** Stage 6 (Trained Model, Embedding, Evaluation, and Anomaly Artefact Integration)  
**Authoritative Specification:** `PROJECT.md`

> **Mandatory Research Disclaimer**  
> *"This is a research and education prototype. It is not a diagnosis. A pathologist must review any finding."*

---

## 1. Project Overview

### 1.1 Objective and Intended Use
ColoVision is a web-based research and education platform for analyzing Hematoxylin and Eosin (H&E) stained colorectal histology images. It provides tissue classification across nine fixed histological categories, model-specific visual explanations, embedding-based unusual-pattern scoring, multi-model comparison, privacy-preserving run history, and structured Markdown/PDF reporting.

ColoVision is strictly non-diagnostic. Outputs never claim cancer diagnosis or clinical malignancy; anomaly findings are consistently phrased as **"unusual pattern"** findings requiring pathologist review.

### 1.2 Fixed Nine Colorectal Tissue Categories
All loaders, models, knowledge entries, APIs, and UI charts adhere strictly to the fixed 9-class index order defined in `PROJECT.md` Section 3.1 and `src/data/dataset.py`:

| Index | Code | Full Tissue Name |
|---:|---|---|
| 0 | `ADI` | Adipose |
| 1 | `BACK` | Background (no tissue) |
| 2 | `DEB` | Debris |
| 3 | `LYM` | Lymphocytes |
| 4 | `MUC` | Mucus |
| 5 | `MUS` | Smooth muscle |
| 6 | `NORM` | Normal colon mucosa |
| 7 | `STR` | Cancer-associated stroma |
| 8 | `TUM` | Colorectal adenocarcinoma epithelium |

### 1.3 Datasets and Scientific Protocol
- **NCT-CRC-HE-100K (Training & Validation):** Used for model training, hyperparameter tuning, anomaly detector fitting, threshold calibration, and validation evaluation.
- **CRC-VAL-HE-7K (Locked Final Test Set):** Reserved strictly for one-time final evaluation (`experiments/phase4/metrics_test.json`). Never used for training, tuning, or threshold selection. `src/registry/model_registry.py` enforces this rule by rejecting `test.csv` split hashes in model metadata.

### 1.4 Three Canonical Model Approaches
1. **Path Foundation + Logistic Regression** (`path-foundation-logistic-regression`): 384-d `google/path-foundation` embeddings + L2-regularized linear probe (`embedding_classifier`). Explainability: top-3 similar training patches + k-NN unusual-pattern heatmap. Requires isolated TensorFlow environment.
2. **Custom CNN** (`custom-cnn`): 5-block Conv2d + BatchNorm + Dropout2d architecture trained from scratch (`cnn`). Explainability: Grad-CAM on the final convolutional layer.
3. **ConvNeXt-Tiny** (`convnext-tiny`): ImageNet-pretrained `ConvNeXt-Tiny` with two-stage fine-tuning (`cnn`). Explainability: Grad-CAM on `features[-1]`.

---

## 2. Stage-Wise Implementation Summary (Stages 2–5)

### Stage 2 — Frontend Shell, Visual Design System & Reusable Components
- Created an isolated web virtual environment (`.venv_web`, Python 3.12, `--system-site-packages`, keeping TensorFlow isolated and global Python packages unmodified).
- Built the dark scientific UI inspired by digital pathology software: deep navy background (`#070B0E`), slate surfaces (`#0D141B` / `#131D27`), restrained teal/mint accents (`#14B8A6`, `#2DD4BF`), restrained H&E-inspired secondary accents, Plus Jakarta Sans / Inter UI typography, and JetBrains Mono for codes/versions/metrics.
- Implemented persistent left sidebar navigation (`Analyze`, `Compare`, `History`, `Models`, `About`), top bar with live API connectivity indicator, explicit `DEMO Preview` toggle, and mandatory non-diagnostic disclaimer banner.
- Built reusable HTML/CSS components (`frontend/components/ui.py`) and custom Lucide-style SVG icons (`frontend/components/icons.py`) rendered as base64 `data:image/svg+xml` images inside Streamlit's native `st.html()` to completely prevent raw HTML leakage and DOMPurify `<svg>` stripping.

### Stage 3 — Analyze Workflow, Knowledge Base & PDF Reporting
- Implemented end-to-end specimen validation (`frontend/services/analyze_engine.py`): format allowlist (`PNG`, `JPG`, `JPEG`, `TIF`, `TIFF`), 20 MB upload cap, corruption/decode verification, 16-bit/grayscale-to-RGB normalization, dimension bounds (`64×64` to `8192×8192`), and deterministic tissue-quality checks (pixel variance, saturation ratio, aspect ratio).
- Implemented `PROJECT.md` Section 9.2 patch-grid workflow: native `224×224` single-patch analysis vs. whole-image + covering `224×224` patch-grid overlay (capped at 64 tiles) for larger images.
- Implemented confidence gating (`PROVISIONAL_CONFIDENCE_THRESHOLD = 0.60`, explicitly flagged uncalibrated), `BACK` class handling, and honest `"Unable to assess"` / `"model_unavailable"` fallback states without fabricating predictions.
- Implemented non-invasive Grad-CAM hook cleanup inside `analyze_engine.py` (preserving protected `src/explain/gradcam.py`).
- Created the structured 9-class tissue knowledge base (`src/knowledge/tissue_knowledge.json` + `src/knowledge/loader.py`), explicitly marked `PENDING_HUMAN_VERIFICATION`.
- Created structured report templates (`src/report/templates.py`), Markdown report renderer (`src/report/generator.py`), and `fpdf2` PDF exporter (`src/report/pdf_export.py`).

### Stage 4 — Compare, History, Models & About Pages
- **Compare (`frontend/views/compare.py`, `frontend/services/compare_service.py`):** Evaluates one specimen across available inference-ready models, displays per-model predictions, probabilities, anomaly counts, and measured inference latency (ms), highlights model agreement/disagreement without claiming superiority from a single specimen, and separates single-image outputs from the locked Phase 4 test-set benchmark.
- **History (`frontend/views/history.py`, `src/registry/run_history.py`):** Privacy-first SQLite database (`experiments/runs/history.db`) storing SHA-256 image hashes and run metadata by default (original images are stored only with explicit user consent and removed upon run deletion). Supports search, model/class/status filters, detail inspection, report preview, PDF download, CSV export, and confirmed record deletion.
- **Models (`frontend/views/models.py`, `frontend/services/model_catalog.py`):** Dynamically inspects `experiments/models/` and `experiments/phase4/metrics_test.json` to report a 5-stage lifecycle per model family: *Implemented*, *Registered*, *Trained*, *Val/Test Evaluated*, and *Available for Inference*, safely handling missing weights or corrupt metadata.
- **About (`frontend/views/about.py`):** Concise visual overview of objectives, datasets, 3×3 tissue class grid backed by the knowledge loader, three model families, project workflow, technology stack, limitations, and mandatory disclaimer.

### Stage 5 — FastAPI Backend & Streamlit HTTP Integration
- Implemented the FastAPI backend (`backend/`) with Pydantic v2 schemas, environment configuration (`backend/config.py`), CORS for localhost:8501, and threadpool isolation (`run_in_threadpool`) for blocking image/model/SQLite work.
- Reused existing Stage 3–4 services without duplicating business logic, while enforcing strict filesystem path and secret redaction across all JSON responses.
- Built `frontend/services/api_client.py` (`ColoVisionApiClient` using `httpx` with per-operation timeouts) and `frontend/services/frontend_bridge.py` to route all five Streamlit views through FastAPI over HTTP when online, with clean offline fallback when the API is unreachable.

---

## 3. Technical Architecture

### 3.1 Implemented Website & Backend Folder Structure

```text
colorectal-tissue-classification-assistant/
├── .streamlit/
│   └── config.toml                    # Dark Streamlit theme & minimal client chrome
├── backend/
│   ├── __init__.py
│   ├── config.py                      # BackendSettings & COLOVISION_* env configuration
│   ├── main.py                        # FastAPI create_app(), CORS, threadpool routes, error handlers
│   ├── schemas.py                     # Pydantic v2 response models (path/secret redacted)
│   └── services.py                    # Service adapters wrapping analyze/catalog/compare/history/pdf
├── frontend/
│   ├── __init__.py
│   ├── app.py                         # Streamlit entry point, sidebar, topbar, routing, disclaimer
│   ├── config.py                      # Canonical models, 9 tissue classes, limits, disclaimer text
│   ├── state.py                       # Session state, DEMO toggle, live /health polling
│   ├── styles/
│   │   └── theme.css                  # Dark navy/slate/teal-mint & H&E scientific stylesheet
│   ├── components/
│   │   ├── __init__.py
│   │   ├── icons.py                   # Lucide-style SVGs encoded as base64 data URIs
│   │   └── ui.py                      # Native st.html() render helpers, cards, badges, headers
│   ├── services/
│   │   ├── __init__.py
│   │   ├── analyze_engine.py          # Validation, tiling, model inspection, inference, Grad-CAM
│   │   ├── api_client.py              # httpx FastAPI client (configurable URL & timeouts)
│   │   ├── compare_service.py         # Multi-model comparison & agreement/disagreement logic
│   │   ├── frontend_bridge.py         # HTTP-first router with graceful offline local fallback
│   │   └── model_catalog.py           # 5-stage registry lifecycle & Phase 4 benchmark loader
│   └── views/
│       ├── __init__.py
│       ├── about.py                   # About page (GET /knowledge)
│       ├── analyze.py                 # Analyze workspace (GET /models, POST /analyze, /runs/{id}/pdf)
│       ├── compare.py                 # Compare view (GET /models, POST /compare)
│       ├── history.py                 # History view (GET/DELETE /runs, GET /runs/{id}/pdf)
│       └── models.py                  # Models registry view (GET /models)
├── src/
│   ├── knowledge/
│   │   ├── loader.py                  # Reusable JSON knowledge loader with safe fallback
│   │   └── tissue_knowledge.json      # 9-class tissue reference (pending human verification)
│   ├── registry/
│   │   ├── model_registry.py          # Existing immutable ML registry (PROTECTED / untouched)
│   │   └── run_history.py             # Privacy-first SQLite run history store
│   └── report/
│       ├── generator.py               # Markdown report composer
│       ├── pdf_export.py              # fpdf2 PDF generator
│       └── templates.py               # Typed dataclasses for structured analysis reports
└── tests/
    ├── test_stage2_shell.py           # Stage 2 shell, config, CSS/icons, AppTest navigation
    ├── test_stage3_analyze.py         # Stage 3 validation, tiling, gating, knowledge, PDF, Grad-CAM
    ├── test_stage4_pages.py           # Stage 4 catalog, compare, SQLite CRUD, privacy, AppTest
    └── test_stage5_api.py             # Stage 5 FastAPI endpoints, error codes, redaction, HTTP bridge
```

### 3.2 Frontend-to-Backend Communication Flow
1. On load, `frontend/state.py` calls `GET /health` via `ColoVisionApiClient` (`COLOVISION_API_URL`, default `http://127.0.0.1:8000`).
2. All five views call `frontend/services/frontend_bridge.py` instead of touching backend internals directly.
3. When the API is online, uploads (`POST /analyze`, `POST /compare`), catalog reads (`GET /models`), knowledge queries (`GET /knowledge`), history operations (`GET/DELETE /runs`), and PDF exports (`GET /runs/{id}/pdf`) flow over HTTP.
4. Binary overlays (`original`, `patch_grid`, `gradcam`, `anomaly_heatmap`) are returned as base64-encoded PNGs and decoded on the frontend via `decode_png_b64()`.
5. If the API is offline, the status indicator clearly displays offline status and falls back gracefully so the UI never crashes.

### 3.3 SQLite Run History & Privacy Architecture
- Default path: `experiments/runs/history.db` (override via `COLOVISION_HISTORY_DB`).
- Default privacy mode (`store_image_consent = False`): stores only `image_sha256`, filename, dimensions, model name/version, status, predicted class, probabilities JSON, anomaly summary, inference latency, and report payload.
- Opt-in consent mode (`store_image_consent = True`): stores the uploaded image under `experiments/runs/consented_images/` and deletes the stored file automatically when the run is deleted.
- API responses expose only `has_stored_image: bool` — local file paths are never exposed over HTTP.

### 3.4 Model Registry & Knowledge-Base Integration
- Model discovery reads `experiments/models/<model_name>/<version>/metadata.json` via `src/registry/model_registry.py` and inspects weight presence, `preprocess.json`, `metrics_val.json`, `metrics_test.json`, `anomaly/`, and `embeddings/train.npz`.
- Tissue knowledge is loaded from `src/knowledge/tissue_knowledge.json` through `src/knowledge/loader.py`, with graceful fallback cards if an entry is missing or malformed.

---

## 4. API Documentation

Base URL: `http://127.0.0.1:8000` · OpenAPI / Swagger UI: `http://127.0.0.1:8000/docs` · API Version: `0.5.0`

| Method | Endpoint | Request Inputs | Success Output (`200 OK`) | Error Responses |
|---|---|---|---|---|
| `GET` | `/health` | None | `HealthResponse`: `status`, `service`, `api_version`, `registered_models_count`, `inference_ready_count`, `tf_worker_available`, `history_db_ready`, `provisional_confidence_threshold`, `threshold_calibrated` | — |
| `GET` | `/models` | None | `ModelsResponse`: `canonical` (3 families with 5-stage `lifecycle`, `latest`, `versions`), `extra_versions`, `phase4_benchmark`, `notes` (all local paths redacted) | — |
| `POST` | `/analyze` | Multipart `file` (PNG/JPG/TIF, ≤20 MB); Form fields: `model_name`, `model_version`, `confidence_threshold` (`0.0–1.0`), `save_run` (`bool`), `store_image_consent` (`bool`), `demo_mode` (`bool`) | `AnalyzeResponse`: `analysis_id`, `timestamp_utc`, `assessment_status` (`completed` / `unable_to_assess` / `model_unavailable` / `demo_preview`), `report`, `markdown_report`, `viewer_modes_available`, `viewer_mode_notes`, `patch_predictions`, `visuals` (base64 PNGs), `saved_run_id`, `saved_created` | `400` empty/corrupt/invalid image; `413` >20 MB; `415` unsupported format; `422` invalid form/threshold; `503` history DB failure |
| `POST` | `/compare` | Multipart `file`; Form fields: `model_ids` (JSON array or comma-separated `name/version`), `confidence_threshold`, `demo_mode` | `CompareResponse`: `specimen_filename`, `specimen_width`, `specimen_height`, `specimen_sha256`, `agreement_status`, `agreement_label`, `distinct_predictions`, `assessed_count`, `unable_count`, `entries` (per-model prediction, confidence, probabilities, anomaly status, `inference_time_ms`) | `400`, `413`, `415`, `422` invalid `model_ids` JSON or threshold, `503` |
| `GET` | `/runs` | Query params: `search` (≤120 chars), `model`, `tissue_class`, `status`, `limit` (`1–500`, default `200`) | `RunListResponse`: `total`, `count`, `runs` (`RunSummarySchema[]`; includes `has_stored_image` bool, never file paths) | `422` invalid query range; `503` DB unavailable |
| `GET` | `/runs/{run_id}` | Path `run_id` (`^[A-Za-z0-9._-]{1,80}$`) | `RunDetailSchema`: full run summary + `probabilities`, `report_markdown`, `report_json` | `400` invalid `run_id` format; `404` run not found; `503` DB unavailable |
| `DELETE` | `/runs/{run_id}` | Path `run_id` | `DeleteRunResponse`: `deleted` (`true`), `run_id` (also removes consented image file if stored) | `400`, `404`, `503` |
| `GET` | `/runs/{run_id}/pdf` | Path `run_id` | Raw `application/pdf` binary stream with `Content-Disposition: attachment; filename="colovision_{run_id}.pdf"` | `400`, `404`, `503` |
| `GET` | `/knowledge` | None | `KnowledgeListResponse`: `entries` (all 9 tissue classes), `verified_count`, `total_count` | — |
| `GET` | `/knowledge/{code}` | Path `code` (case-insensitive, e.g. `TUM`, `NORM`) | `TissueKnowledgeSchema`: `code`, `name`, `definition`, `main_cells`, `microscopic_appearance`, `function`, `relevance_to_colon`, `disease_associations`, `sources`, `verified_by`, `is_verified`, `verification_label`, `is_fallback` | `404` unknown tissue code |

**Security & Redaction Guarantees:**
- `backend/services.py` strips `registry_path`, `stored_image_path`, `reliability_plot`, `weights_path`, and converts `similar_patch_paths` to basenames before serializing responses.
- `RunHistoryError` exceptions return `503 Service Unavailable` with a generic message instead of exposing SQLite file paths or stack traces.

---

## 5. Running Instructions

### 5.1 Environment Setup
The web application uses a dedicated Python 3.12 environment (`.venv_web`) created with `--system-site-packages` so existing PyTorch/FastAPI/Uvicorn packages are reused without modifying global packages and without installing TensorFlow into the PyTorch environment:

- Required web packages in `.venv_web`: `fastapi`, `uvicorn`, `python-multipart`, `httpx`, `streamlit`, `fpdf2`, `plotly`, `pytest`, `pillow`, `numpy`, `pydantic`.
- Keep TensorFlow (`tensorflow`, `huggingface-hub`) isolated in a separate environment (e.g., `.venv_embed`) for Path Foundation embedding extraction / worker serving.

### 5.2 Start Commands (Run in Two Terminals from Repository Root)

**Terminal 1 — FastAPI Backend:**
```powershell
.\.venv_web\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Streamlit Frontend:**
```powershell
.\.venv_web\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501 --server.headless true --server.maxUploadSize 20
```

*(Note: `--server.maxUploadSize 20` enforces the 20 MB upload limit consistently with `backend/config.py` without modifying `.streamlit/config.toml`.)*

### 5.3 Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `COLOVISION_API_URL` | `http://127.0.0.1:8000` | Backend base URL used by Streamlit `ColoVisionApiClient` |
| `COLOVISION_REGISTRY_ROOT` | `experiments/models` | Model registry root directory |
| `COLOVISION_EXPERIMENTS_ROOT` | `experiments` | Root for `experiments/phase4/metrics_test.json` |
| `COLOVISION_EMBEDDINGS_DIR` | `embeddings` | Directory containing `train.npz`, `val.npz`, `test.npz` |
| `COLOVISION_HISTORY_DB` | `experiments/runs/history.db` | SQLite run history path |
| `COLOVISION_KNOWLEDGE_PATH` | `src/knowledge/tissue_knowledge.json` | Curated tissue knowledge JSON |
| `COLOVISION_MAX_UPLOAD_MB` | `20` | Backend upload size limit (MB) |
| `COLOVISION_CONFIDENCE_THRESHOLD` | `0.60` | Default confidence threshold (provisional until calibrated) |
| `COLOVISION_TF_WORKER_URL` | *(unset)* | Optional isolated TensorFlow / Path Foundation worker endpoint |
| `COLOVISION_CORS_ORIGINS` | `http://localhost:8501,http://127.0.0.1:8501` | Allowed browser CORS origins |

### 5.4 Local URLs
- **Streamlit Web Application:** `http://localhost:8501`
- **FastAPI Backend Base:** `http://127.0.0.1:8000`
- **FastAPI Interactive Docs (Swagger):** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

---

## 6. Testing and Verification

### 6.1 Automated Test Results (Verified via `pytest` in `.venv_web`)

| Test Suite | Test File(s) | Result |
|---|---|---|
| Existing Phase 1–4 ML & Registry Suites | `test_pathfound_embed.py` (6), `test_phase1.py` (4), `test_phase2.py` (8), `test_phase34.py` (4), `test_registry.py` (3) | **25 passed** |
| Stage 2–4 Website Suites | `test_stage2_shell.py` (4), `test_stage3_analyze.py` (7), `test_stage4_pages.py` (5) | **16 passed** |
| Stage 5 FastAPI & Frontend Bridge Suite | `test_stage5_api.py` (4) | **4 passed** |
| **Combined Automated Test Suite** | **All 9 test files under `tests/`** | **45 / 45 passed** (`0 failed`, `0 skipped`) |

*(Note: Pre-Stage-5 existing tests total 41 [25 Phase 1–4 ML/registry + 16 Stage 2–4 website], plus 4 Stage 5 tests = 45/45 passed. One benign `StarletteDeprecationWarning` about `httpx` vs `httpx2` is emitted by FastAPI's `TestClient`.)*

### 6.2 Automated HTML Rendering Audit
Ran the read-only Streamlit `AppTest` rendering audit across all 5 pages (`Analyze`, `Compare`, `History`, `Models`, `About`) in default, normal, and `DEMO Preview` states:
- **Result:** **11 / 11 passed** (`0` markdown HTML leaks, `0` raw `<svg>` tags, `0` unbalanced `<div>` tags).

### 6.3 Automated vs. Manual Browser Verification
- **Automated Verification Completed:** All 45 `pytest` tests (including Streamlit `AppTest` page renders, FastAPI `TestClient` endpoint/error/redaction tests, synthetic registered CNN inference + Grad-CAM + PDF generation tests, and HTTP bridge round-trips), plus live Uvicorn (`127.0.0.1:8000`) and Streamlit (`localhost:8501`) daemon startup verification.
- **Manual Browser Verification Status:** Automated Chrome DevTools inspection was unavailable in this environment (`DevToolsActivePort` not active), so live interactive visual inspection (drag-and-drop file upload, hover/focus polish, responsive tablet/desktop viewport behavior, and manual Swagger UI testing) should be performed directly in a local browser at `http://localhost:8501` and `http://127.0.0.1:8000/docs`.

---

## 7. Current Limitations

1. **No Trained Model Artefacts Integrated Yet:** `experiments/models/`, `experiments/phase4/`, `embeddings/`, and `checkpoints/` do not yet exist in the repository. All models report honest `Not registered` / `model_unavailable` states (with explicit `DEMO Preview` opt-in only).
2. **Isolated Path Foundation TensorFlow Worker Not Configured:** TensorFlow is intentionally kept out of `.venv_web`. Live inference for `path-foundation-logistic-regression` requires configuring the isolated TensorFlow environment/worker (`COLOVISION_TF_WORKER_URL` or `.venv_embed`).
3. **Provisional Uncalibrated Confidence Threshold (`0.60`):** `PROVISIONAL_CONFIDENCE_THRESHOLD = 0.60` (`CONFIDENCE_THRESHOLD_CALIBRATED = False`) is a configurable placeholder until Stage 6 validation calibration results are integrated.
4. **Tissue Knowledge Pending Human Verification:** All nine entries in `src/knowledge/tissue_knowledge.json` are explicitly flagged `"verified_by": "PENDING_HUMAN_VERIFICATION"` and require human domain review before clinical/educational release.
5. **Real Inference, Anomaly Heatmaps & Similar Patches Depend on Stage 6 Artefacts:** Real model probabilities, Grad-CAM maps on trained weights, k-NN unusual-pattern heatmaps, top-3 similar training patches, and locked Phase 4 benchmark charts automatically activate once Stage 6 artefacts are registered in the expected schema.

---

## 8. Stage 6 Teammate Handoff Guide

Stage 6 integrates the trained models, embeddings, anomaly detector, and evaluation artefacts from Colab/Kaggle without overwriting or refactoring existing website/ML code.

### 8.1 Expected Model Registry Directory Structure
`src/registry/model_registry.py` (`save_model_version` / `list_models` / `load_model`) and `frontend/services/model_catalog.py` discover models dynamically under `experiments/models/<model_name>/<version>/`:

```text
experiments/
├── models/
│   ├── path-foundation-logistic-regression/
│   │   └── v001/
│   │       ├── weights.joblib               # Trained sklearn LogisticRegression / Pipeline
│   │       ├── metadata.json                # Required registry metadata
│   │       ├── preprocess.json              # Exact preprocessing parameters
│   │       ├── class_names.json             # Fixed 9-class list ["ADI", ..., "TUM"]
│   │       ├── metrics_val.json             # Validation metrics (NCT-CRC-HE-100K val)
│   │       ├── metrics_test.json            # Optional per-model final test metrics
│   │       └── anomaly/
│   │           ├── detector.npz             # Fitted k-NN / distance detector (src/anomaly/)
│   │           └── thresholds.json          # Calibrated validation thresholds
│   ├── custom-cnn/
│   │   └── v001/
│   │       ├── weights.pt                   # PyTorch state_dict() (weights_only=True compatible)
│   │       ├── metadata.json                # Must include model_module, model_class, model_config
│   │       ├── preprocess.json
│   │       ├── class_names.json
│   │       ├── metrics_val.json
│   │       └── metrics_test.json            # Optional (also read from experiments/phase4/metrics_test.json)
│   └── convnext-tiny/
│       └── v001/
│           ├── weights.pt                   # PyTorch state_dict() (weights_only=True compatible)
│           ├── metadata.json                # Must include model_module, model_class, model_config
│           ├── preprocess.json
│           ├── class_names.json
│           ├── metrics_val.json
│           └── metrics_test.json
└── phase4/
    └── metrics_test.json                    # Locked CRC-VAL-HE-7K final comparison across models

embeddings/
├── train.npz                                # Required for top-3 similar training patches & k-NN fitting
├── val.npz                                  # Validation embeddings (probe tuning & threshold calibration)
├── robust_val.npz                           # Optional perturbed validation embeddings
└── test.npz                                 # Locked CRC-VAL-HE-7K embeddings (final eval only)
```

### 8.2 Exact Artefact Requirements by Model

1. **Path Foundation + Logistic Regression (`path-foundation-logistic-regression`)**
   - `model_type`: `"embedding_classifier"`, `weights_file`: `"weights.joblib"`.
   - Trained linear probe saved via `joblib.dump()` (exposing `.predict_proba(X)` returning shape `(N, 9)` in fixed class order).
   - `embeddings/train.npz` (and `val.npz`, `test.npz`) with canonical keys verified by `tests/test_pathfound_embed.py` (`embeddings`, `labels`, `paths` / relative paths matching split CSV order).
   - `anomaly/detector.npz` + `anomaly/thresholds.json` calibrated strictly on validation data via `src/anomaly/`.
   - Isolated TensorFlow worker (`.venv_embed` + `HF_TOKEN` + `google/path-foundation`) wired to `COLOVISION_TF_WORKER_URL` for live uploaded-image embedding extraction.

2. **Custom CNN (`custom-cnn`)**
   - `model_type`: `"cnn"`, `weights_file`: `"weights.pt"` (saved with `torch.save(model.state_dict(), ...)` so `torch.load(..., weights_only=True)` succeeds cleanly).
   - `metadata.json` **must** specify `model_module` (allowed: `src.models.*`, `torch.nn`, or `torchvision.models`), `model_class` (e.g., `CustomCNN`), and `model_config` (constructor kwargs).
   - `preprocess.json` with exact normalization `mean`, `std`, `input_size` (`224`), and resize/interpolation parameters used during training.

3. **ConvNeXt-Tiny (`convnext-tiny`)**
   - `model_type`: `"cnn"`, `weights_file`: `"weights.pt"` (`state_dict()` compatible with `weights_only=True`).
   - `metadata.json` **must** specify `model_module` (e.g., `src.models.convnext` or `torchvision.models`), `model_class`, and `model_config` (ensuring `num_classes=9` and `weights=None` at inference load time so it does not attempt to download ImageNet weights).
   - `preprocess.json` with exact ImageNet normalization (`mean: [0.485, 0.456, 0.406]`, `std: [0.229, 0.224, 0.225]`, `input_size: 224`).

4. **Shared Metadata, Class Names & Evaluation Metrics**
   - `class_names.json`: Exact 9-element list `["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]`.
   - `metadata.json`: Includes `model`, `version`, `model_type`, `date`, `seed`, `hyperparameters`, `split_csv_sha256` (`train` and `val` only — **never** `test`), `training_time_seconds`, `weights_file`, `git_commit`.
   - `metrics_val.json` / `metrics_test.json`: Contains `accuracy`, `macro_f1`, `per_class` (precision/recall/F1), `confusion_matrix` (`9×9` int matrix), optional `ece` and `latency` (`milliseconds` or `cpu_milliseconds_per_sample`).
   - `experiments/phase4/metrics_test.json`: Top-level `{"models": {"<model_name>/<version>": { ... }}}` structure consumed directly by `load_phase4_benchmark()` in `frontend/services/model_catalog.py`.

### 8.3 Non-Destructive Integration & Verification Steps
1. **Register models cleanly:** Use `save_model_version()` in `src/registry/model_registry.py` (which writes atomically and prevents overwriting existing versions). Never overwrite existing `v001` directories — increment to `v002` if retraining.
2. **Do not modify core website architecture or protected test files:** The FastAPI backend and Streamlit pages discover newly registered models automatically via `GET /models`.
3. **Wire the isolated TF worker for Path Foundation:** Keep `tensorflow` inside `.venv_embed` and expose a lightweight embedding endpoint referenced by `COLOVISION_TF_WORKER_URL`, rather than installing TensorFlow into `.venv_web`.
4. **Update calibrated threshold once validation calibration is ready:** Update `CONFIDENCE_THRESHOLD_CALIBRATED` and default threshold only after validation calibration results are saved and verified.
5. **Verify immediately after placing artefacts:**
   - Call `GET http://127.0.0.1:8000/health` and confirm `registered_models_count` and `inference_ready_count` reflect the integrated models.
   - Call `GET http://127.0.0.1:8000/models` and confirm all 5 lifecycle stages (`Implemented`, `Registered`, `Trained`, `Val/Test Evaluated`, `Inference Ready`) populate accurately without warnings.
   - Re-run `.\.venv_web\Scripts\python.exe -m pytest tests/ -v` to confirm all 45 existing tests still pass alongside new Stage 6 integration tests.

---

## 9. Stage 7 Recommendations (Post-Integration End-to-End Testing)

Once Stage 6 artefacts are integrated, complete Stage 7 verification before final project submission:

1. **Real Inference & Explainability Verification:** Test native `224×224` and larger multi-patch H&E images across all three trained models; verify probability distributions sum to `1.0`, Grad-CAM overlays align with tissue regions for Custom CNN & ConvNeXt-Tiny, and unusual-pattern heatmaps + top-3 similar patches render for Path Foundation.
2. **Confidence Gating & Calibration Validation:** Verify calibrated confidence cutoffs trigger `"Unable to assess"` on low-confidence, blurred, non-tissue, and `BACK` specimens.
3. **Compare & Locked Benchmark Verification:** Confirm side-by-side multi-model comparisons show real inference times and agreement/disagreement, and verify the locked `CRC-VAL-HE-7K` benchmark displays exact metrics and `9×9` confusion matrices.
4. **Run History & PDF Export QA:** Save real runs with both default (hash-only) and consented-image modes, verify PDF downloads include real metrics/explanations/disclaimer, and verify deletion removes both SQLite rows and consented image files.
5. **Edge-Case, Fault-Isolation & Responsive Browser Testing:** Test corrupt/oversized/grayscale/16-bit TIFF uploads, stop the TF worker to confirm PyTorch CNN models still work without crashing the app, and test desktop + tablet viewports in Chrome/Edge.
6. **Human Knowledge Sign-Off:** Have a qualified reviewer verify all nine entries in `src/knowledge/tissue_knowledge.json` and update `"verified_by"` from `"PENDING_HUMAN_VERIFICATION"`.
