# 📜 Proof of Work & Empirical Lineage Archive

**Project:** Quantization-Aware Ternary Distillation of Generative Micro-Language Models for Resource-Efficient Edge Deployment  
**Student:** Mayank Rana (Scholar No. 24U021026) | V Semester B.Tech CSE (AI), IIIT Bhopal  
**Supervisor / Guide:** Dr. Yatendra Sahu  

---

## 🎯 Purpose of This Archive
This directory preserves the complete experimental proof of work, raw Kaggle training telemetry, executed notebook logs, and earlier project milestones across every iteration. **Historical records have been carefully archived here rather than deleted.**

---

## 📂 Archive Structure

```
proof_of_work/
├── kaggle_4epoch_raw_results/      # [Stage 3 - Final 4-Epoch Run (Tracked on GitHub)]
│   ├── baseline_results.json       # Model A: Baseline FP16 (4 epochs, 20,000 steps)
│   ├── qat_results.json            # Model C: Ternary QAT (4 epochs, 20,000 steps)
│   └── kd_qat_results.json         # Model D: KD + Ternary QAT (4 epochs, 20,000 steps)
│
├── executed_notebooks/             # [Executed Notebook Logs (Tracked on GitHub)]
│   └── run_experiments_kaggle_executed.ipynb  # Full T4 GPU execution log from Run #2
│
├── previous_run_artifacts/         # [Stages 1 & 2 Artifacts & Legacy Scripts (Tracked on GitHub)]
│   ├── kaggle_final_results.json   # Early 1-epoch preliminary telemetry
│   ├── kaggle_final_results(1).json# Run #2 1-epoch 30K factorial results
│   ├── experiment_comparison.png   # Earlier empirical chart
│   ├── experiment_comparison (1).png # Run #2 4-panel chart
│   └── ...                         # Archived preliminary evaluation & checkpoint scripts
│
├── presentation_decks/             # [Alternative Deck Versions & Notes]
│   ├── PPT_README.md               # Presentation notes & speaking script
│   ├── PERSONAL_README.md          # Personal notes & checklist
│   └── *.pptx (local archive)      # Historical slide deck variants
│
├── legacy_report_drafts/           # [Local Archive (Gitignored)] Old HTML/PDF/DOCX/SVG drafts
└── legacy_local_checkpoints/       # [Local Archive (Gitignored)] Heavy .safetensors & snapshots
```

---

## 🔬 Experimental Progression Summary

| Stage | Training Regime | Key Configuration | Empirical Outcome | Archive Location |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Run #1)** | 1 Epoch · Preliminary trial | Single-domain & unquantized vocab check | Identified embedding snapping collapse; motivated BitNet b1.58 protocol. | `previous_run_artifacts/` |
| **Stage 2 (Run #2)** | 1 Epoch · 30,000 samples (3,731 steps) | Balanced corpus (60/20/20), FP32 vocab interfaces | Proved KD reduces WikiText PPL (**67.40 $\to$ 55.82**); identified 1-epoch underfitting & delimiter mismatch. | `executed_notebooks/` & `previous_run_artifacts/` |
| **Stage 3 (Run #3 — Final)** | **4 Epochs · 80,000 samples (20,000 steps)** | **50% WikiText-103, 31.25% Alpaca, 18.75% TinyStories + prompt fix** | **Model C WikiText PPL 37.47 ($\downarrow 44.4\%$); Model D WikiText PPL 30.49 ($\downarrow 45.4\%$, 18.6% KD error recovery); coherent instructions.** | `kaggle_4epoch_raw_results/` (aggregated in [`../results/`](../results/)) |
