# Run Path Foundation embeddings

The official [Hugging Face model card](https://huggingface.co/google/path-foundation) documents `from_pretrained_keras("google/path-foundation")`, TensorFlow float32 inputs scaled to `[0, 1]`, 224 x 224 RGB patches, and 384-dimensional outputs. The model repository is gated: review and accept the [Health AI Developer Foundations terms](https://developers.google.com/health-ai-developer-foundations/terms), and authenticate using a Hugging Face read token in `HF_TOKEN`.

## Colab or Kaggle

1. Enable a GPU runtime.
2. Clone or upload this project, the `splits/` CSV files, and the datasets at the paths referenced in those CSVs. Never include these private data files in Git.
3. Accept the model terms in your Hugging Face account, create a read token, and set it as a notebook secret/environment variable named `HF_TOKEN`. Do not put the token in a cell or file.
4. Install the separate model dependencies:

   ```python
   %pip install -r requirements_embed.txt
   ```

5. From the project root, run:

   ```python
   !python src/models/pathfound_embed.py --batch-size 128
   ```

The script processes the CSVs in their existing row order and writes `embeddings/train.npz`, `embeddings/val.npz`, and `embeddings/test.npz`. Each archive contains `embeddings` with shape `(N, 384)`, `labels`, and original CSV `paths`. It saves atomic per-batch checkpoints, so rerunning resumes completed batches; existing final archives are verified and not overwritten. Test embeddings are generated only as a persisted Phase 2 extraction artifact and must not be loaded for training, tuning, or model selection.

Run the workflow once all three archives exist, then verify them against their CSVs before starting the linear probe. The user must have accepted the model terms; an HF token alone does not grant gated access.
