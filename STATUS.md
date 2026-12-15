# Project status

Next action: place the unzipped outputs locally, then continue from Phase 2 task 2 (probe)

## Repository setup

- [x] 1. Audit and start status tracking — existing Phase 1 outputs, source, tests, and split CSVs were inspected; this file records verified and missing work.
- [x] 2. Repo structure and docs — `.gitignore`, `README.md`, package initializers, and `notebooks/` placement are in place; no `temp/` tree was found.
- [!] 3. Initial local commit — blocked because the sandbox cannot start shell commands without local-network access; remaining commits and push are likewise unavailable.

## Phase 1

- [ ] 1. Quality checks — Kaggle notebook audits both datasets; outputs are pending its run.
- [ ] 2. Counts and samples — Kaggle notebook generates CRC-VAL counts/plot and sample grids for both; outputs are pending its run.
- [ ] 3. Color comparison — Kaggle notebook compares sampled RGB mean/std and records a conclusion; NORM vs NONORM remains a TEAM DECISION.
- [ ] 4. Split verification — Kaggle notebook remaps and verifies counts, class proportions, relative paths, and no overlap; outputs are pending its run.
- [x] 5. Tests — VS Code test runner completed the current suite: 8 passed, 0 failed.
- [ ] 6. Report — Kaggle notebook writes run-derived JSON, report, and figures, including the no-patient-ID limit; outputs are pending its run.

## Phase 2

- [!] 1. Embeddings — Kaggle notebook runs the extraction script and checks train/val outputs; test embeddings are only generated and never scored. No archives exist until the notebook runs.
- [!] 2. Linear probe — stopped by instruction until all three embedding archives are produced.
- [!] 3. Registry — stopped by instruction until the embedding blocker is cleared.
- [!] 4. Anomaly detector — stopped by instruction until the embedding blocker is cleared.
- [!] 5. Anomaly report — stopped by instruction until calibration outputs exist.
- [!] 6. Tests — embedding archive tests passed in the 8-test run; probe/anomaly roundtrip, calibration, score, and test-split protections are stopped by the embedding blocker.
- [!] 7. Summary and checklist — stopped by instruction until Phase 2 work can be completed.

## Kaggle run steps

1. Make sure GitHub `main` contains `requirements_embed.txt`, `src/models/pathfound_embed.py`, and `src/data/kaggle_phase1.py`; upload/open [notebooks/kaggle_phase1_phase2.ipynb](notebooks/kaggle_phase1_phase2.ipynb) in Kaggle.
2. Enable Internet and a T4 GPU; attach the NCT-CRC-HE-100K and CRC-VAL-HE-7K Kaggle datasets. Edit `NCT_INPUT` and `CRC_INPUT` in the setup cell to their mounted `/kaggle/input/...` directories.
3. Accept Google's terms at https://developers.google.com/health-ai-developer-foundations/terms and the gated model conditions at https://huggingface.co/google/path-foundation. Add a Kaggle Secret named `HF_TOKEN` containing a Hugging Face read token.
4. Run all notebook cells from top to bottom. Download `/kaggle/working/phase1_outputs.zip` and `/kaggle/working/embeddings.zip` from Kaggle Outputs.
5. Unzip the Phase 1 archive into local `experiments/phase1/` and the embedding archive into local `embeddings/`. Then continue from Phase 2 task 2 (probe).
