# Project status

Next action: complete the missing Phase 1 CRC-VAL analyses in a data-enabled runtime, then follow the HF/GPU steps below to generate all three embedding archives; local commits and push remain blocked by shell access.

## Repository setup

- [x] 1. Audit and start status tracking — existing Phase 1 outputs, source, tests, and split CSVs were inspected; this file records verified and missing work.
- [x] 2. Repo structure and docs — `.gitignore`, `README.md`, package initializers, and `notebooks/` placement are in place; no `temp/` tree was found.
- [!] 3. Initial local commit — blocked because the sandbox cannot start shell commands without local-network access; remaining commits and push are likewise unavailable.

## Phase 1

- [ ] 1. Quality checks — saved NCT report records size, corruption, and hashes; CRC-VAL audit is missing.
- [ ] 2. Counts and samples — NCT counts/grid exist; CRC-VAL counts, plot, and class sample grid are missing.
- [ ] 3. Color comparison — NCT-only sampled RGB statistics exist; CRC-VAL comparison, plot, conclusion, and NORM/NONORM team decision are missing.
- [ ] 4. Split verification — train/val counts and disjointness are recorded; stratification, test overlap, and relative paths remain unverified.
- [x] 5. Tests — VS Code test runner completed the current suite: 8 passed, 0 failed.
- [ ] 6. Report — partial NCT JSON and figures exist; final report, CRC-VAL results, and no-patient-ID limit need consolidation from saved outputs.

## Phase 2

- [!] 1. Embeddings — extraction script, instructions, and archive-validation tests are added; no `embeddings/*.npz` files exist. User steps: accept Google's Health AI terms at https://developers.google.com/health-ai-developer-foundations/terms and gated model access at https://huggingface.co/google/path-foundation; create a Hugging Face read token and set it as `HF_TOKEN`; on Colab/Kaggle GPU, place the three split CSVs and referenced images in the project paths, install `requirements_embed.txt`, run `python src/models/pathfound_embed.py --batch-size 128`, and confirm `embeddings/{train,val,test}.npz` exist. The required local commit is blocked by shell access.
- [!] 2. Linear probe — stopped by instruction until all three embedding archives are produced.
- [!] 3. Registry — stopped by instruction until the embedding blocker is cleared.
- [!] 4. Anomaly detector — stopped by instruction until the embedding blocker is cleared.
- [!] 5. Anomaly report — stopped by instruction until calibration outputs exist.
- [!] 6. Tests — embedding archive tests passed in the 8-test run; probe/anomaly roundtrip, calibration, score, and test-split protections are stopped by the embedding blocker.
- [!] 7. Summary and checklist — stopped by instruction until Phase 2 work can be completed.
