---
title: NLP Text Summarization with DistilBART
emoji: 📝
colorFrom: indigo
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

An English news text summarization demo using DistilBART (`sshleifer/distilbart-cnn-6-6`), a pretrained encoder-decoder model. The model is downloaded from Hugging Face on first launch unless `distilbart_model/` is included.


The app downloads the public DistilBART checkpoint from Hugging Face on first use; the large local checkpoint is intentionally not stored in Git.

