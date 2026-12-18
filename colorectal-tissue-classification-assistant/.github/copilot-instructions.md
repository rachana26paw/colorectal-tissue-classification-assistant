# Rules (ColoVision, see PROJECT.md only if a prompt names a section)
- Research prototype, NOT diagnostic. Use "unusual pattern", never "disease/cancer detected".
- 9 classes, fixed index order: ADI,BACK,DEB,LYM,MUC,MUS,NORM,STR,TUM (0-8).
- Seed 42. Save configs. Never invent numbers; all reported numbers come from saved files.
- NEVER read splits/test.csv or test embeddings in training/tuning code (test is for Phase 4 only).
- Code in modules under src/. Short names, short comments. No notebooks for logic.
- Data/embeddings/weights are never committed to git.
- Output style: edit files directly. Do not paste code in chat. Do not explain. Do not print long logs.
  Finish with max 5 lines: files changed, commands to run, pass/fail.
- Heavy jobs (embedding, training) are written as scripts for Colab/Kaggle GPU, not run here.