# Official Experimental Results & Empirical Verification
**Project:** Quantization-Aware Ternary Distillation of Generative Micro-Language Models for Resource-Efficient Edge Deployment  
**Investigator:** Mayank Rana (Scholar No. 24U021026, V Semester B.Tech CSE / CSE-AI, IIIT Bhopal)  
**Supervisor / Guide:** Dr. Yatendra Sahu, Department of CSE, IIIT Bhopal  

---

## 1. Directory Contents & Verified Deliverables

| File Name | Description | Status |
| :--- | :--- | :--- |
| [`model_benchmark_summary.csv`](model_benchmark_summary.csv) | Master benchmark metrics CSV across Models A, C, and D (4 epochs), core vs. total footprint, and throughput. | Verified Empirical Data |
| [`kaggle_final_results.json`](kaggle_final_results.json) | Complete training histories (20,000 steps per model across 4 epochs), validation perplexities, and text outputs. | Verified Real (Run #3) |
| [`kaggle_final_report.json`](kaggle_final_report.json) | Machine-readable JSON summary of 4-epoch metrics, epoch averages, and KD recovery stats. | Verified Real (Run #3) |
| [`kaggle_final_report.md`](kaggle_final_report.md) | Comprehensive research markdown comparing Run #2 (1-epoch) vs. Run #3 (4-epoch), KD recovery, and memory math. | Verified Real (Run #3) |
| [`experiment_comparison.png`](experiment_comparison.png) | High-resolution 3-panel publication chart showing 20,000-step loss trajectories and tri-dataset PPL comparisons. | Verified Real (300 DPI) |
| [`training_loss_curves.png`](training_loss_curves.png) | Individual smoothed 20,000-step training curves with epoch boundaries marked across Models A, C, and D. | Verified Real |
| [`epoch_convergence.png`](epoch_convergence.png) | Epoch-wise average training loss trajectory (Epochs 1 to 4). | Verified Real |
| [`old_vs_new_comparison.png`](old_vs_new_comparison.png) | Direct 1-epoch (Run #2) vs. 4-epoch (Run #3) perplexity improvement comparison across all three domains. | Verified Real |
| [`sample_text_generations.json`](sample_text_generations.json) | Qualitative text continuations across narrative, factual, and instruction prompts (`### Instruction` / `### Response`). | Verified Real (Run #3) |
| [`HONEST_MEMORY_FOOTPRINT_ANALYSIS.md`](HONEST_MEMORY_FOOTPRINT_ANALYSIS.md) | Mathematical audit of parameter storage across FP32, FP16, and 2-bit packing regimes. | Verified Architectural Audit |
| [`honest_model_size_manifest.json`](honest_model_size_manifest.json) | Machine-readable breakdown of tensor groups (core linear projections, embeddings, LM head). | Verified Architectural Audit |

---

## 2. Master Empirical Benchmark Matrix (Run #3 — 4 Epochs)

*Trained on Kaggle NVIDIA Tesla T4 GPU · 80,000-sample knowledge-boosted mixture (50% WikiText-103, 31.25% Alpaca-52K, 18.75% TinyStories) · 20,000 gradient steps per model*

| Model ID | Architecture | Precision | Supervision | TinyStories PPL | WikiText-103 PPL | Alpaca-52K PPL | Ep-4 Avg Loss | Linear Core (MB) | Total Footprint (MB) | Core Compression | Throughput |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A** | SmolLM-135M | FP16 | Hard CE | **3.54** | **22.63** | **2.74** | 1.6987 | 155.65 MB | 256.6 MB | 1.00x (Ref) | 26.9 tok/s |
| **Model C** | SmolLM-135M | 1.58-bit Ternary | Hard CE | **4.20** | 37.47 | **3.53** | 2.1171 | **19.45 MB** | 245.85 MB | **8.00x** | 11.0 tok/s |
| **Model D (Hero)** | SmolLM-135M | 1.58-bit Ternary | Teacher KD + CE | 4.27 | **30.49** | 4.16 | **1.8514** | **19.45 MB** | 245.85 MB | **8.00x** | 12.3 tok/s |

*(Note: Total footprint of 245.85 MB preserves `embed_tokens` and `lm_head` in FP32 per the BitNet b1.58 protocol; tied 2-bit embeddings yield 26.53 MB.)*

---

## 3. Core Discoveries & Verified Conclusions

1. **KD Perplexity Recovery on Complex Vocabulary:** Temperature-softened distillation from `SmolLM-360M-Instruct` ($\tau = 2.0, \alpha = 0.5$) reduces the ternary student's WikiText-103 perplexity by **18.6%** (**37.47 $\to$ 30.49**, an absolute drop of **6.98 PPL points**) and achieves lower training convergence loss (**1.8514** vs. **2.1171**).
2. **Multi-Epoch Ternary Optimization Gain (Run #2 vs. Run #3):** Extending training from 1 epoch (3,731 steps) to 4 epochs (20,000 steps) on the knowledge-boosted mixture reduced ternary perplexity across every dataset:
   - **WikiText-103 PPL:** Model C dropped **−44.4%** ($67.40 \to 37.47$); Model D dropped **−45.4%** ($55.82 \to 30.49$).
   - **Alpaca-52K PPL:** Model C dropped **−67.9%** ($10.99 \to 3.53$); Model D dropped **−60.3%** ($10.47 \to 4.16$).
   - **TinyStories PPL:** Model C dropped **−12.1%** ($4.78 \to 4.20$); Model D dropped **−12.1%** ($4.86 \to 4.27$).
3. **Instruction Prompt Alignment:** Standardizing delimiters (`### Instruction:\n...\n\n### Response:\n`) across training and inference resolved numeric repetition artifacts seen in preliminary runs and enabled coherent instruction completion.
4. **Honest Memory Accounting (Linear Core vs. Full Model):**
   - **Linear Core:** 77.8M parameters compressed by **8.00×** from 155.65 MB (FP16) down to **19.45 MB** (2-bit packing).
   - **Total Model (Untied FP32 Vocabularies):** 19.45 MB core + 113.25 MB `embed_tokens` + 113.25 MB `lm_head` $\approx$ **245.85 MB**.
   - **Tied 2-Bit Embedding Configuration (Future Target):** $19.45\text{ MB} + 7.08\text{ MB} = \mathbf{26.53\text{ MB}}$, fitting directly inside $\le 32\text{ MB}$ edge SRAM.
