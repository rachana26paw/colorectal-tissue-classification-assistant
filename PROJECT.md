# PROJECT.md: Histopathological Image Classification for Colorectal Tissue Analysis

Team: Rachana, Meghna, Vineeth
Status: research and education prototype. It is NOT a diagnostic tool.

## 0. How to use this file (rules for the builder LLM)

1. Read this whole file before you write code.
2. Build one phase at a time. Do not start the next phase until the current phase meets its acceptance criteria (Section 8).
3. Never invent results. Every number in a report must come from a saved run.
4. Never use the test set (CRC-VAL-HE-7K) for training, tuning, or model selection. Use it once, in Phase 4, for the final scores.
5. Set random seeds. Save every config. Make every run repeatable.
6. If a fact in this file is marked CHECK or OPEN, ask the team or check the official source. Do not guess.
7. Keep code in modules. Do not put everything in one file.
8. Use simple names and short comments.

## 1. Goal

Build a tool where a user uploads an H&E colorectal tissue image. The tool does these steps:

1. It classifies the tissue into 9 classes.
2. It shows facts about the predicted tissue from a prepared knowledge file.
3. It cuts the image into patches and checks each patch for unusual patterns.
4. It highlights unusual patches.
5. It writes a short report.
6. The user can choose which model to use, and can compare results from different models.

The words "unusual pattern" are used on purpose. The system does not name a disease and does not diagnose.

## 2. Fixed decisions

| Item | Decision |
|---|---|
| Training and validation data | NCT-CRC-HE-100K, split into two parts (train and validation) |
| Test data | CRC-VAL-HE-7K, used only for the final test |
| Not used | PathMNIST (28 x 28 pixels). Reason: too small for Path Foundation |
| Models | A. Path Foundation + classifier. B. Custom CNN. C. ConvNeXt-Tiny (pretrained, torchvision) |
| Anomaly method | Distance in Path Foundation embedding space (Section 6) |
| Visual explanation | Grad-CAM on the CNN models (B and C) |
| Interface | Website with model selector, saved runs, and compare page |

## 3. Datasets

Source: https://zenodo.org/record/1214456 (license CC BY 4.0). CHECK the license text before you publish.

| Feature | NCT-CRC-HE-100K | CRC-VAL-HE-7K |
|---|---|---|
| Images | 100,000 | 7,180 |
| Patients | 86 slides (patient IDs not available) | 50 patients |
| Overlap | none with CRC-VAL | none with NCT-CRC-HE-100K |
| Size | 224 x 224 px, 0.5 microns per pixel | same |
| Color | Macenko-normalized (a NONORM version also exists) | CHECK on the Zenodo page |
| Role here | train + validation | final test |

### 3.1 The 9 classes (index order must be the same in all code)

| Index | Code | Tissue |
|---|---|---|
| 0 | ADI | Adipose |
| 1 | BACK | Background (no tissue) |
| 2 | DEB | Debris |
| 3 | LYM | Lymphocytes |
| 4 | MUC | Mucus |
| 5 | MUS | Smooth muscle |
| 6 | NORM | Normal colon mucosa |
| 7 | STR | Cancer-associated stroma |
| 8 | TUM | Colorectal adenocarcinoma epithelium |

### 3.2 Split policy

- Split NCT-CRC-HE-100K into train and validation. Default: 80% / 20%, stratified by class, seed 42. The team can change the ratio.
- Save the split as files (`splits/train.csv`, `splits/val.csv`). Each row holds file path and label. Never re-split by accident.
- CRC-VAL-HE-7K is the test set. Save it as `splits/test.csv`. Lock it. No training or tuning code may read it until Phase 4.
- KNOWN LIMIT: NCT has no patient IDs. Patches from one patient can be in both train and validation. The validation score can be too high. Use validation only to tune settings and choose the model. Report final results from the test set only. State this limit in the report.
- The classes are only roughly balanced. Do not judge a model by accuracy alone. Use macro-F1 and per-class recall.

## 4. System architecture

```
ColoVision/
├── PROJECT.md
├── data/                 # raw data (not in git)
├── splits/               # train.csv, val.csv, test.csv
├── src/
│   ├── data/             # loaders, augmentation, checks
│   ├── models/           # pathfound.py, custom_cnn.py, convnext_tiny.py
│   ├── anomaly/          # detector.py, calibrate.py
│   ├── explain/          # gradcam.py
│   ├── knowledge/        # tissue_knowledge.json, loader.py
│   ├── report/           # templates, generator.py
│   ├── registry/         # model registry, run history
│   └── eval/             # metrics, calibration, robustness
├── backend/              # FastAPI app
├── frontend/             # website
├── notebooks/            # exploration only
├── experiments/          # saved runs, metrics, figures
├── tests/
├── requirements.txt
└── README.md
```

## 5. Phases

### Phase 1: Data engineering

Tasks:
1. Download both datasets. Check file counts: 100,000 and 7,180.
2. Check for corrupt files, wrong sizes, and duplicates.
3. Count images per class for each dataset. Plot the counts.
4. Show sample images per class.
5. Compare color statistics of NCT and CRC-VAL (mean and spread per channel). Decide if a color step is needed. This answers the CHECK in Section 3.
6. Make the stratified train/validation split. Save it. Lock the test list.
7. Write PyTorch data loaders. Add augmentation for training only: flips, 90-degree rotations, small color jitter.
8. Write unit tests: no file in two splits, correct class order, correct shapes.

Acceptance: split files exist. Tests pass. A data report (counts, samples, color check) is saved in `experiments/phase1/`.

### Phase 2: Path Foundation model and anomaly detector

Model: Google Path Foundation (Hugging Face: `google/path-foundation`). Input: 224 x 224 patch. Output: 384-number embedding. CHECK the model card for the current loading method. It may need TensorFlow. If so, use a separate environment or export embeddings to files, so the PyTorch code stays simple. You must accept the terms of use on Hugging Face.

Tasks:
1. Make embeddings for all train, validation, and test images. Save them as files. Do this once.
2. Train a logistic regression classifier on train embeddings. Tune on validation. This is the "linear probe". Optional: a small 2-layer MLP, and k-NN.
3. Save the best classifier with its metadata (Section 7).
4. Build the anomaly detector (Section 6).
5. Do NOT score the test set yet.

Acceptance: validation macro-F1 and per-class recall are saved. Anomaly detector is saved with its threshold and its calibration report.

### Phase 3: Custom CNN

Tasks:
1. Build a small CNN from scratch (for example 4 to 5 conv blocks with batch norm, pooling, dropout, and a 9-class output).
2. Train with the augmentation from Phase 1. Use early stopping on validation macro-F1.
3. Log loss and metric curves (TensorBoard or MLflow).
4. Save the best weights and metadata.

Acceptance: model trains, curves are saved, validation metrics are saved.

### Phase 4: ConvNeXt-Tiny, comparison, Grad-CAM

Tasks:
1. Load ConvNeXt-Tiny with ImageNet weights from torchvision. Replace the last linear layer of the classifier with 9 outputs. Input size is 224 x 224 (same as the data).
2. Stage 1: train only the last layer. Stage 2: fine-tune all layers with a low learning rate. Save both versions.
3. Add Grad-CAM for the custom CNN and for ConvNeXt-Tiny. For ConvNeXt-Tiny, use the output of the last feature stage (`model.features[-1]`) as the target layer. CHECK that the heatmap looks correct on sample images.
4. Run all models on the TEST set once. Save a results table.
5. Compare: accuracy, macro-F1, per-class precision and recall, confusion matrix, inference time, model size.
6. Error analysis: list the most confused class pairs. Show Grad-CAM for 10 correct and 10 wrong cases.
7. Calibration: compute expected calibration error. Draw reliability plots.
8. Robustness: test blur, brightness, and color changes on the test set.

ConvNeXt-Tiny notes:
- Size: about 28.6 million parameters. The fp32 weight file is about 110 MB. CHECK the torchvision model page for the current numbers.
- Training settings (defaults, tune on validation): AdamW optimizer, learning rate about 1e-4 for fine-tuning, weight decay 0.05, cosine schedule, mixed precision, batch size 32 to 64. A free Colab or Kaggle GPU is enough.
- Use the same augmentation, split, and early-stopping rule as the custom CNN. Then the comparison is fair.
- Optional: add ResNet18 as an older baseline to show the effect of a newer architecture. Add it only if time allows.

Acceptance: one results table with all models on the test set. Figures saved. A short written analysis is saved.

### Phase 5: Website

See Section 9. Acceptance: a user can upload an image, choose a model, see the full result, save the run, and compare runs.

## 6. Anomaly detection

Purpose: flag patches that look unusual compared with normal examples of the predicted tissue class.

Method (default):
1. For each class, collect the Path Foundation embeddings of its training images.
2. For a new patch, get its embedding and the predicted class.
3. Score = mean distance to its k nearest training embeddings of that class (default k = 10). Use cosine distance. A Mahalanobis distance is an option to compare.
4. Set the threshold per class. Default: the 95th percentile of scores on validation images of that class. The team can change this.
5. For the website heatmap: cut the uploaded image into 224 x 224 patches (with overlap if needed), score each patch, and draw the scores as a color overlay.

Rules:
- The output text is "unusual pattern". Never write "disease", "cancer detected", or "malignant".
- NCT images come from cancer patients. A "normal" class patch may still hold unseen changes. State this limit.
- No labeled abnormal data exists for most classes. We cannot measure true accuracy. Use these checks instead:
  a. Synthetic anomalies (blur, noise, stain shift, patches from other classes). Report detection rate.
  b. Cross-class test: a TUM patch scored against the NORM reference should score high. Report it.
  c. Optional: a pathologist reviews 50 to 100 flagged patches.
- Report all three limits in the final report.

## 7. Model registry and versioning

Every trained model is saved as a version in `experiments/models/<name>/<version>/` with:
- the weights file,
- `metadata.json`: model name, version, date, git commit, seed, dataset split file hashes, all hyperparameters, training time,
- `metrics_val.json` (validation scores),
- `metrics_test.json` (added in Phase 4 only).

The registry code lists all versions. The website reads this list for the model selector. A model version is never overwritten. A new training run makes a new version number.

## 8. Evaluation plan

| Metric | Use |
|---|---|
| Accuracy | overall (do not use alone) |
| Macro-F1 | main score |
| Per-class precision and recall | find weak classes |
| Confusion matrix | find confused pairs |
| Expected calibration error | check if probabilities are reliable |
| Robustness drop | score change under blur, brightness, color change |
| Inference time and model size | cost comparison |

Research questions:
1. Does a foundation model with a simple classifier match or beat a CNN trained on the same data?
2. Does transfer learning (ConvNeXt-Tiny) beat a CNN built from scratch?
3. How much does the score drop from validation to the new-patient test set?
4. Which classes are confused, and does Grad-CAM show why?
5. Can the system say "unable to assess" when it should?

## 9. Website

### 9.1 Pages
1. **Analyze**: upload an image, choose a model, run.
2. **Compare**: choose a saved run or run the same image on several models. Show results side by side.
3. **History**: list saved runs. Open, delete, or export.
4. **Models**: list model versions with their validation and test scores.
5. **About**: scope, limits, and the not-for-diagnosis statement.

### 9.2 Analyze flow
1. Check the file: allowed types (png, jpg, tif), size limit, readable. Reject images that are not tissue-like (for example very low variance, or very high anomaly on all patches). Show a clear message.
2. Show a model selector filled from the registry. Default: the best validation model.
3. If the image is not 224 x 224: classify the whole image resized, and also run the patch grid. Show both.
4. Show: predicted class, probabilities for all 9 classes, the knowledge card for the class.
5. Show Grad-CAM only if the selected model is a CNN. For Path Foundation, show the 3 most similar training images instead.
6. Show the anomaly heatmap and the list of flagged patches.
7. Return "Unable to assess" when: top probability is below the confidence threshold, the image fails the checks, or the predicted class is BACK.
8. Show the report. Offer a PDF download.

### 9.3 Saved runs
Each run stores: run ID, time, image hash (not the image, unless the user agrees), model name and version, predictions, probabilities, anomaly scores, flagged patches, and the report text. Tell the user what is stored. Let the user delete it.

### 9.4 Compare page
- Same image, several models: table of predicted class, confidence, anomaly count, run time.
- Show if the models agree. Highlight disagreement.
- Model-level view: a table of saved test metrics per model version.
- Do not call a model "better" from one image. State that the test-set table is the fair comparison.

### 9.5 API (FastAPI)
- `GET /models`
- `POST /analyze` (image, model_id) returns the result object
- `GET /runs`, `GET /runs/{id}`, `DELETE /runs/{id}`
- `POST /compare` (image, list of model_ids)
- `GET /knowledge/{class_code}`

Frontend: Streamlit for a fast version, or a simple web page that calls the API. OPEN: the team chooses.

## 10. Knowledge file

File: `src/knowledge/tissue_knowledge.json`. One entry per class. Schema:

```json
{
  "code": "ADI",
  "name": "Adipose tissue",
  "definition": "",
  "main_cells": "",
  "microscopic_appearance": "",
  "function": "",
  "relevance_to_colon": "",
  "disease_associations": "",
  "sources": [],
  "verified_by": ""
}
```

Rules:
- A team member fills each field from a textbook or a reliable source. Put the source in `sources`.
- Mark `verified_by` with the name of the person who checked it. The builder LLM must not invent these facts. It may draft text, but a human must verify it.
- The report uses only these fields for biological facts.

## 11. Report generator

- Use fixed templates with fields filled from model outputs and the knowledge file.
- Sections: image summary, predicted class and confidence, tissue facts, Grad-CAM (if available), anomaly result, limits.
- Separate "model observation" from "established fact" in the text.
- Always include this text: "This is a research and education prototype. It is not a diagnosis. A pathologist must review any finding."
- Optional: use an LLM only to improve wording. It may read the knowledge file and model outputs only. It must not add medical claims.

## 12. Tech stack

Python. PyTorch and torchvision. Path Foundation (check the model card; it may need TensorFlow). scikit-learn. NumPy, Pandas. OpenCV, Pillow. Matplotlib, Seaborn. Grad-CAM library or own code. FastAPI. Streamlit or a web page. TensorBoard or MLflow. pytest. Colab or Kaggle GPU is enough.

## 13. Risks and limits

| Risk | Action |
|---|---|
| Validation score too high (no patient IDs) | Report test-set scores as the final result |
| Color differences between datasets | Check in Phase 1. Test color augmentation and normalization |
| Anomaly detector cannot be measured fully | Use synthetic tests, cross-class test, and optional pathologist review |
| Confident wrong predictions | Calibration check. "Unable to assess" path |
| Model names a disease without proof | Use only "unusual pattern" text |
| Uploaded image is out of scope | Input checks and rejection message |
| User data privacy | Store minimum data. Let the user delete runs |
| Path Foundation license and framework | Read the model card and terms before Phase 2 |

## 14. Open decisions

1. Split ratio for NCT (default 80/20).
2. Use the normalized or NONORM version of NCT. Check CRC-VAL color first.
3. Frontend: Streamlit or web page.
4. Report text: templates only, or templates plus a constrained LLM.
5. Confidence threshold for "Unable to assess" (set from validation calibration).
6. Optional: add an MLP or k-NN on Path Foundation embeddings.
7. Optional: pathologist review of anomaly results.
8. GPU access: Colab, Kaggle, or local.

## 15. Phase checklist

- [ ] Phase 1: data checked, split saved, loaders and tests done
- [ ] Phase 2: embeddings, classifier, anomaly detector done
- [ ] Phase 3: custom CNN done
- [ ] Phase 4: ConvNeXt-Tiny, Grad-CAM, test-set comparison done
- [ ] Phase 5: website with model selector, saved runs, compare page done
- [ ] Final report and presentation
