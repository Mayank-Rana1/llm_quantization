# 🚀 Kaggle Execution Guide: LLM Quantization & Distillation

This folder contains all standalone notebooks and CLI scripts needed to train, evaluate, and benchmark models on Kaggle GPUs (NVIDIA T4 or P100).

---

## 📊 1. Pretraining vs. QAT Adaptation: What Are We Actually Doing?

A common question in project evaluation and viva defense is:
> *"Why are we training on 80,000 samples over 4 epochs rather than 2.1 million stories from scratch?"*

Here is the exact scientific and empirical answer:

| Metric | Phase 1: Pretraining (Foundational) | Phase 2: QAT Adaptation (This Project — Run #3) |
| :--- | :--- | :--- |
| **Teacher (`SmolLM-360M`)** | Pretrained on **600 Billion tokens** (FineWeb-Edu, Cosmopedia v2) | Frozen reference teacher providing softened logit targets ($\tau=2.0$) |
| **Student (`SmolLM-135M`)** | Pretrained on **28 Billion tokens** (Cosmopedia v2) | Initialized from pretrained FP weights |
| **Core Objective** | Teach English syntax, grammar, story generation, and semantics | Re-align continuous latent weights into a discrete $\{-\Delta, 0, +\Delta\}$ ternary lattice |
| **Compute Scale** | Hundreds of GPU-hours on clusters | **80,000 samples × 4 epochs (20,000 steps / model)** (~4.1–5.2 hrs per notebook on T4 GPU) |
| **Literature Standard** | Chinchilla scaling laws | Follows *BitNet b1.58 (Microsoft, 2024)* and *LLM-QAT (Meta, 2023)* QAT adaptation protocol |

**Key Takeaway:** We are **not** training a model from scratch. The student already possesses English vocabulary and syntax; our objective is **Quantization-Aware Multi-Task Adaptation**, boosting complex knowledge (50% WikiText-103) and instruction alignment (31.25% Alpaca-52K) so discrete ternary weights converge smoothly without overfitting.

---

## 📁 2. Files in this Folder

### A. Modular 4-Epoch Knowledge-Boosted Notebooks (Final Run #3 Protocol)
*Trained on 80,000 samples (50.0% WikiText-103 + 31.25% Alpaca-52K + 18.75% TinyStories) for 4 full epochs (20,000 steps per model).*

| Notebook | Target Model | Epochs | Approx. Runtime | Generated Outputs |
| :--- | :--- | :---: | :---: | :--- |
| [`run1_model_a_baseline_fp16.ipynb`](run1_model_a_baseline_fp16.ipynb) | **Model A (Baseline FP16)** | 4 | ~4.1 hours | `baseline_results.json`, `baseline_training_plot.png`, checkpoints |
| [`run2_model_c_ternary_qat.ipynb`](run2_model_c_ternary_qat.ipynb) | **Model C (Ternary QAT)** | 4 | ~4.1 hours | `qat_results.json`, `qat_training_plot.png`, checkpoints |
| [`run3_model_d_kd_ternary_qat.ipynb`](run3_model_d_kd_ternary_qat.ipynb) | **Model D (KD + Ternary QAT)** | 4 | ~5.2 hours | `kd_qat_results.json`, `kd_qat_training_plot.png`, checkpoints |
| [`run4_aggregate_and_compare.ipynb`](run4_aggregate_and_compare.ipynb) | **Final Comparison & Figures** | N/A | ~5 mins | `kaggle_final_results_4epochs.json`, `experiment_comparison_4epochs.png` |

### B. Legacy Single-Session Notebook & Modular CLI Scripts
| File | Purpose |
| :--- | :--- |
| [`run_experiments_kaggle.ipynb`](run_experiments_kaggle.ipynb) | Earlier unified single-session 1-epoch factorial notebook (Run #2). |
| [`train_kaggle.py`](train_kaggle.py) | Modular CLI training script with AMP, dynamic scale $\Delta$, and periodic checkpointing. |
| [`evaluate_kaggle.py`](evaluate_kaggle.py) | Tri-dataset evaluation script (`TinyStories`, `WikiText-103`, `Alpaca-52K`), PPL, footprint, and throughput. |
| [`run_all_experiments.py`](run_all_experiments.py) | Master CLI runner automating sequential training and evaluation across conditions. |

---

## ⚡ 3. Running Modular Notebooks on Kaggle (Recommended)

Because training 20,000 steps per model requires ~4–5 hours on a single Kaggle T4 GPU, execution is split into 3 independent notebooks so each run finishes well under Kaggle's 12-hour session timeout (~13.4 hours total across the 30-hour weekly quota):

1. Open [Kaggle](https://www.kaggle.com/) $\to$ **Create** $\to$ **New Notebook** $\to$ **File $\to$ Import Notebook**.
2. Set **Accelerator:** **GPU T4 x1** and toggle **Internet: ON**.
3. Run each session autonomously via **"Save Version" $\to$ "Save & Run All (Commit)"**:
   - **Session 1:** [`run1_model_a_baseline_fp16.ipynb`](run1_model_a_baseline_fp16.ipynb) $\to$ downloads `baseline_results.json`
   - **Session 2:** [`run2_model_c_ternary_qat.ipynb`](run2_model_c_ternary_qat.ipynb) $\to$ downloads `qat_results.json`
   - **Session 3:** [`run3_model_d_kd_ternary_qat.ipynb`](run3_model_d_kd_ternary_qat.ipynb) $\to$ downloads `kd_qat_results.json`
4. **Session 4 (Aggregation):** Upload the 3 JSON files to [`run4_aggregate_and_compare.ipynb`](run4_aggregate_and_compare.ipynb) $\to$ generates the final comparison table and 3-panel publication chart (`experiment_comparison_4epochs.png`).

---

## 🛡️ 4. Crash Resiliency & Checkpointing

- **Cosine Schedule + Warmup:** 5% linear warmup followed by cosine decay down to 0.1× base LR prevents late-stage ternary oscillation.
- **Intermediate Checkpointing:** Every **500 steps** in the modular notebooks (or **250 steps** in `train_kaggle.py`), model weights, tokenizer, and step history are saved cleanly to `/kaggle/working/checkpoints/<mode>/`.
