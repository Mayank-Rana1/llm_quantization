# 🚀 Kaggle Execution Guide: LLM Quantization & Distillation

This folder contains all artifacts, scripts, and notebooks needed to train, evaluate, and benchmark your models on Kaggle GPUs (NVIDIA T4 or P100).

---

## 📊 1. Pretraining vs. QAT Adaptation: What Are We Actually Doing?

A common question in project evaluation and viva defense is:
> *"Why are we training on 15,000–30,000 samples when the full dataset has 2.1 million stories?"*

Here is the exact scientific and empirical answer:

| Metric | Phase 1: Pretraining (Foundational) | Phase 2: QAT Adaptation (This Project) |
| :--- | :--- | :--- |
| **Teacher (`SmolLM-360M`)** | Pretrained on **600 Billion tokens** (FineWeb-Edu, Cosmopedia v2) | Frozen reference teacher providing continuous logit targets |
| **Student (`SmolLM-135M`)** | Pretrained on **28 Billion tokens** (Cosmopedia v2) | Initialized from pretrained FP weights |
| **Core Objective** | Teach English syntax, grammar, story generation, and semantics | Re-align continuous latent weights into a discrete $\\{- \Delta, 0, +\Delta\\}$ ternary lattice |
| **Compute Scale** | Hundreds of GPU-hours on clusters | **15,000 – 30,000 samples** (~2M to 4M tokens) in **12–25 minutes** |
| **Literature Standard** | Chinchilla scaling laws | Follows *BitNet b1.58 (Microsoft, 2024)* and *LLM-QAT (Meta, 2023)* QAT post-training protocol |

**Key Takeaway:** We are **not** training a model from scratch! The student already possesses full English vocabulary and grammar. Our goal is **Quantization-Aware Fine-Tuning**, which requires 2M–5M tokens for the latent master weights to cluster around the ternary quantization lattice without degradation.

---

## 📁 2. Files in this Folder

### A. New Modular 4-Epoch Knowledge-Boosted Notebooks (Recommended for Rigorous Research)
*Trained on 80,000 samples (50.0% WikiText-103 + 31.25% Alpaca-52K + 18.75% TinyStories) for 4 full epochs (20,000 steps).*

| Notebook | Target Model | Epochs | Approx. Runtime | Generated Outputs |
| :--- | :--- | :---: | :---: | :--- |
| [`run1_model_a_baseline_fp16.ipynb`](file:///c:/Users/Mayank%20Rana/Desktop/llm_quantization_starter/kaggle/run1_model_a_baseline_fp16.ipynb) | **Model A (Baseline FP16)** | 4 | ~4.1 hours | `baseline_results.json`, `baseline_training_plot.png`, checkpoints |
| [`run2_model_c_ternary_qat.ipynb`](file:///c:/Users/Mayank%20Rana/Desktop/llm_quantization_starter/kaggle/run2_model_c_ternary_qat.ipynb) | **Model C (Ternary QAT)** | 4 | ~4.1 hours | `qat_results.json`, `qat_training_plot.png`, checkpoints |
| [`run3_model_d_kd_ternary_qat.ipynb`](file:///c:/Users/Mayank%20Rana/Desktop/llm_quantization_starter/kaggle/run3_model_d_kd_ternary_qat.ipynb) | **Model D (KD + Ternary QAT)** | 4 | ~5.2 hours | `kd_qat_results.json`, `kd_qat_training_plot.png`, checkpoints |
| [`run4_aggregate_and_compare.ipynb`](file:///c:/Users/Mayank%20Rana/Desktop/llm_quantization_starter/kaggle/run4_aggregate_and_compare.ipynb) | **Final Comparison & Figures** | N/A | ~5 mins | `kaggle_final_results_4epochs.json`, `experiment_comparison_4epochs.png` |

### B. Unified Single-Session Notebooks & CLI Scripts
| File | Purpose |
| :--- | :--- |
| [`run_experiments_kaggle.ipynb`](file:///c:/Users/Mayank%20Rana/Desktop/llm_quantization_starter/kaggle/run_experiments_kaggle.ipynb) | Unified 4-model factorial notebook (runs all 4 models sequentially in one session). |
| [`train_kaggle.py`](file:///c:/Users/Mayank%20Rana/Desktop/llm_quantization_starter/kaggle/train_kaggle.py) | Modular CLI training script with AMP FP16, dynamic scale $\Delta$, and periodic intermediate checkpointing every 250 steps. |
| [`evaluate_kaggle.py`](file:///c:/Users/Mayank%20Rana/Desktop/llm_quantization_starter/kaggle/evaluate_kaggle.py) | Tri-dataset evaluation benchmark (`TinyStories`, `WikiText-103`, `Alpaca-52K`), computing Perplexity, footprint in MB, and tokens/sec throughput. |
| [`run_all_experiments.py`](file:///c:/Users/Mayank%20Rana/Desktop/llm_quantization_starter/kaggle/run_all_experiments.py) | Master CLI runner automating sequential training and evaluation across all models. |

---

## ⚡ 3. Scale Presets in `run_experiments_kaggle.ipynb`

In **Cell 6** of the notebook, you can select your training scale:

```python
BUDGET_PRESET = "standard"  # Options: "quick", "standard", "publication", "background"
```

| Preset | Samples | Token Volume | Approx. Time (T4 GPU) | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `"quick"` | 3,000 | ~384,000 | ~3 minutes | Quick sanity run to test pipeline syntax |
| `"standard"` | 15,000 | ~1,920,000 | ~12 minutes | **Recommended Default:** Fast, robust convergence |
| `"publication"` | 30,000 | ~3,840,000 | ~22 minutes | **Best for Final Report:** Deep adaptation, lowest PPL |
| `"background"` | 60,000 | ~7,680,000 | ~40 minutes | Maximum quality for Kaggle Commit runs |

---

## 🛡️ 4. Crash Resiliency & Intermediate Checkpoints

- **Automatic Mixed Precision (AMP FP16):** Uses `torch.cuda.amp.autocast()` and `GradScaler` to run 4x faster on Kaggle's NVIDIA T4 GPU while using less than 3 GB of VRAM.
- **Intermediate Checkpointing:** Every **250 steps**, the model and tokenizer are saved to:
  ```
  /kaggle/working/checkpoints/<model_mode>/
  ```
  Even if your session terminates or you stop early, your progress and trained models are 100% preserved.

---

## 🚀 5. How to Run in Background on Kaggle (No Tab Open Needed)

If you do not want to keep your browser tab open:

1. Open [Kaggle](https://www.kaggle.com/) $\to$ Click **Create** $\to$ **New Notebook**.
2. Go to **File** $\to$ **Import Notebook** $\to$ Upload `run_experiments_kaggle.ipynb`.
3. In the right-hand **Settings** panel:
   - **Accelerator:** Select **GPU T4 x1** (or P100).
   - **Internet:** Toggle **ON** (required to download HuggingFace models & datasets).
4. In Cell 6, select `BUDGET_PRESET = "publication"` (or `"standard"`).
5. At the top right of the Kaggle interface, click **"Save Version"** $\to$ Select **"Save & Run All (Commit)"**.
6. **You can now close your laptop or browser tab.**
   - Kaggle spins up a cloud worker that runs your entire experiment autonomously.
   - When finished, go to the notebook's **Output** tab to download:
     - `kaggle_final_results.json`
     - `experiment_comparison.png`
     - Model checkpoints in `/kaggle/working/checkpoints/`

---

## 🔄 6. Modular 4-Epoch Workflow (Eliminating 1-Epoch & Underfitting Criticisms)

If your reviewers or evaluators ask for **multi-epoch convergence** and **stronger factual knowledge**, use the 3 modular notebooks calibrated for **80,000 samples (50% WikiText, 31% Alpaca, 19% TinyStories)** across **4 full epochs**:

1. **Session 1:** Upload and run `run1_model_a_baseline_fp16.ipynb` (4 epochs, ~4.1h) $\to$ Download `baseline_results.json`.
2. **Session 2:** Upload and run `run2_model_c_ternary_qat.ipynb` (4 epochs, ~4.1h) $\to$ Download `qat_results.json`.
3. **Session 3:** Upload and run `run3_model_d_kd_ternary_qat.ipynb` (4 epochs, ~5.2h) $\to$ Download `kd_qat_results.json`.
4. **Session 4:** Upload `run4_aggregate_and_compare.ipynb` with the 3 JSON files $\to$ Run all cells $\to$ Download the final 3-panel publication figure `experiment_comparison_4epochs.png` and complete academic Markdown/LaTeX comparison table.

**Quota & Compute Budget:**
- **Per-Session Safety:** Longest run is ~5.2 hours (well below Kaggle's 12-hour limit).
- **Weekly GPU Quota:** Total across all 3 models is ~13.4 hours (less than half of Kaggle's 30-hour weekly quota!).
- **Step Volume:** 20,000 gradient steps (320,000 sample exposures), providing deep convergence without overfitting.
