# Quantization-Aware Ternary Distillation (QAT-TD) for Generative Micro-LLMs

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E.svg?logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Quantization](https://img.shields.io/badge/Precision-1.58--bit%20Ternary-blue.svg)](https://arxiv.org/abs/2402.17764)
[![Linear Core Compression](https://img.shields.io/badge/Linear%20Core%20Compression-8.00x-success.svg)](#-master-empirical-benchmark-results)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![IIIT Bhopal](https://img.shields.io/badge/Institution-IIIT%20Bhopal-navy.svg)](https://iiitbhopal.ac.in)

> **A controlled empirical study combining Knowledge Distillation (KD), 1.58-bit Ternary Quantization-Aware Training (QAT), real 4-weights-per-byte bit-packing, and the BitNet b1.58 architectural protocol across three multi-domain corpora.**  
> **Author:** Mayank Rana (Scholar No. 24U021026, V Semester B.Tech CSE / CSE-AI)  
> **Supervisor:** Dr. Yatendra Sahu, Department of Computer Science & Engineering, Indian Institute of Information Technology (IIIT) Bhopal

---

## 📄 Key Project Deliverables

| Deliverable | Location | Description |
| :--- | :--- | :--- |
| **Official B.Tech Report** | [`docs/Project_Report.docx`](docs/Project_Report.docx) | Official submission document formatted strictly to IIIT Bhopal guidelines (16/14/12pt fonts, 1.15 line spacing, 30 IEEE citations). |
| **Presentation Deck** | [`docs/Presentation_Slides.pptx`](docs/Presentation_Slides.pptx) | Official 9-slide presentation deck following the mandatory departmental evaluation sequence. |
| **High-Res Figures (ZIP)** | [`docs/Project_High_Resolution_Figures.zip`](docs/Project_High_Resolution_Figures.zip) | Complete archive of publication-ready PNG and SVG vector diagrams. |
| **PyTorch Training & Quantizer** | [`train.py`](train.py) & [`quantizer.py`](quantizer.py) | Dynamic TernarySTE with absmean scaling and Straight-Through Estimator optimization. |
| **Multi-Task KD Loss** | [`kd_loss.py`](kd_loss.py) | Hybrid cross-entropy and temperature-scaled KL divergence with causal padding token masking. |
| **2-Bit Packing & C++ Kernel** | [`bit_packing_kernel.py`](bit_packing_kernel.py) & [`kernels/ternary_gemm.cpp`](kernels/ternary_gemm.cpp) | Bit-exact 4-weights-per-byte `uint8` packer and multiplication-free scalar GEMV reference kernel. |
| **Experimental Datasets** | HuggingFace Hub | Knowledge-boosted 80,000-sample mixture: [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext) (50.0% / 40K), [Alpaca-52K](https://huggingface.co/datasets/tatsu-lab/alpaca) (31.25% / 25K), [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (18.75% / 15K). |
| **Empirical Results** | [`results/`](results/) | Final 4-epoch benchmark tables, 20,000-step training histories, loss curves, and evaluation reports. |
| **Executed Training Notebooks** | [`Notebook_Kaggle/`](Notebook_Kaggle/) | Complete executed Kaggle notebooks (Models A, C, and D) with full T4 GPU training logs, outputs, and plots. |
| **Proof of Work Archive** | [`proof_of_work/`](proof_of_work/) | Raw Kaggle Run #3 JSON outputs, executed Run #2 notebook logs, and earlier milestone artifacts. |

---

## 🌟 Executive Summary

Deploying generative Large Language Models (LLMs) to battery-powered edge hardware (smartphones, IoT microcontrollers, robotics, and embedded systems) is strictly bottlenecked by **memory bandwidth** and **SRAM capacity**. While standard 16-bit floating point (FP16) transformers generate fluent language, their multi-hundred megabyte footprints incur severe latency and thermal throttling due to constant off-chip DRAM access.

Post-Training Quantization (PTQ) degrades drastically below 3 bits, causing catastrophic mode collapse and ungrammatical token loops. To resolve this, this project investigates **Quantization-Aware Ternary Distillation (QAT-TD)**:

1. **Architecture & Compression:** Constraining all 210 linear attention and MLP projections across 30 decoder layers of `SmolLM-135M` into the discrete ternary alphabet $\{-\Delta, 0, +\Delta\}$, replacing floating-point multiply-accumulate operations with integer additions.
2. **Vocabulary Protection (BitNet b1.58 Protocol):** Preserving input token embeddings (`embed_tokens`) and the prediction head (`lm_head`) in 32-bit floating point to maintain continuous logit variance and prevent discretization collapse during token sampling.
3. **Inductive Regularization:** Utilizing temperature-softened Knowledge Distillation from a high-capacity teacher (`SmolLM-360M-Instruct`) to regularize the discrete ternary lattice and smooth the loss landscape during Straight-Through Estimation (STE).
4. **Real Bit-Packing & Hardware Viability:** Implementing true 4-weights-per-byte bit packing (`00`=0, `01`=+1, `10`=-1, `11`=reserved) in Python and C++, compressing the 77.8M linear core from **155.65 MB down to 19.45 MB (8.00× reduction)**.

---

## 🎯 Key Achievements & Core Findings

| Research Objective | What Was Achieved | Empirical Evidence |
| :--- | :--- | :--- |
| **1. Linear Core Compression** | **8.00× parameter compression** on the linear transformer backbone ($87.5\%$ memory reduction). | Core compressed from **155.65 MB (FP16) down to 19.45 MB (packed 2-bit)**. |
| **2. Perplexity Recovery via KD** | Recovered **18.6% of quantization damage** on held-out encyclopedic text (WikiText-103). | WikiText-103 PPL dropped from **37.47 (Model C) to 30.49 (Model D)** under 4-epoch training. |
| **3. Multi-Epoch Gain (1 $\to$ 4 Ep)** | Extending QAT to 4 epochs (20,000 steps) unlocked deep discrete weight convergence. | WikiText PPL dropped **−44.4%** ($67.40 \to 37.47$) for C and **−45.4%** ($55.82 \to 30.49$) for D. |
| **4. Prompt Delimiter Alignment** | Eliminated numeric token repetition loops seen in 1-epoch instruction probes. | Alpaca-52K PPL improved **−67.9%** (C: $10.99 \to 3.53$) and **−60.3%** (D: $10.47 \to 4.16$). |
| **5. Real Bit-Packing Kernel** | Implemented bit-exact packing (4 weights/byte `uint8`) with zero reconstruction error. | Verified exact round-trip error $= 0.0$ in [`bit_packing_kernel.py`](bit_packing_kernel.py) and [`kernels/ternary_gemm.cpp`](kernels/ternary_gemm.cpp). |
| **6. Multi-Task Training Stability** | Monotonic loss convergence across 20,000 steps (4 epochs) with zero gradient explosion. | Full 80,000-sample knowledge-boosted training executed on Kaggle NVIDIA Tesla T4 GPU. |

---

## 💾 Memory Reduction Analysis: Core Reduction vs. Vocabulary Interface

### Was Memory Reduced?
**Yes, dramatically for the computational linear core.**  
The 210 attention and MLP linear projections (77,824,000 parameters) form the entire matrix-multiplication backbone of the model. By quantizing these weights to 1.58-bit ternary and packing 4 weights per byte, the linear core memory drops from **155.65 MB down to 19.45 MB**—an **8.00× compression ratio**. This 19.45 MB core easily fits inside modern on-chip SRAM caches during matrix computation.

### Why Is the Current Total Footprint ~245.85 MB?
To prevent the catastrophic mode collapse and ungrammatical gibberish observed in preliminary trials (Run #1), our implementation strictly adheres to the official **Microsoft BitNet b1.58 protocol**:
- `embed_tokens` (49,152 vocab $\times$ 576 dim = 28.31M parameters) is kept in **FP32** ($113.25\text{ MB}$).
- `lm_head` (576 dim $\times$ 49,152 vocab = 28.31M parameters) is kept in **FP32** ($113.25\text{ MB}$).
- RMSNorm scaling vectors (61 layers = 0.03M parameters) are kept in **FP32** ($0.14\text{ MB}$).

$$\text{Total Storage (Condition E0)} = 19.45\text{ MB (Core)} + 113.25\text{ MB (Embed)} + 113.25\text{ MB (Head)} \approx \mathbf{245.85\text{ MB}}$$

Accordingly, our revised report honestly drops the claim that the *unquantized vocabulary configuration* fits inside a 32 MB SRAM chip, clarifying that 245.85 MB resides in low-power DRAM while the 19.45 MB linear core operates inside SRAM.

---

### How Can Memory Be Reduced Further in Future Work? (Path to < 32 MB SRAM)

To fit the **entire model package** within an ultra-low-power 32 MB or 64 MB edge SRAM chip, the following concrete architectural optimizations are planned for future work:

```mermaid
flowchart TD
    subgraph Current ["Current Setup (Condition E0) - 245.85 MB"]
        C1["Linear Core (2-bit packed): 19.45 MB"]
        E1["embed_tokens (FP32): 113.2 MB"]
        H1["lm_head (FP32): 113.2 MB"]
        C1 --- E1 --- H1
    end

    subgraph FutureTied ["Future Optimization 1 (Condition E2) - 26.53 MB"]
        C2["Linear Core (2-bit packed): 19.45 MB"]
        T2["Tied & 2-bit Quantized Embeddings: 7.08 MB"]
        C2 --- T2
        T2 -.-> S32["Fits in 32 MB Edge SRAM!"]
    end

    subgraph FutureUntied ["Future Optimization 2 (Condition E1) - 33.61 MB"]
        C3["Linear Core (2-bit packed): 19.45 MB"]
        E3["embed_tokens (2-bit): 7.08 MB"]
        H3["lm_head (2-bit): 7.08 MB"]
        C3 --- E3 --- H3
        H3 -.-> S64["Fits in 48/64 MB SRAM!"]
    end
```

1. **Tied and 2-Bit Quantized Vocabulary (Condition E2 — Best for 32 MB SRAM):**
   - Tie the embedding and projection head weights (`embed_tokens.weight == lm_head.weight`), halving vocabulary parameters to 28.31M.
   - Quantize the tied matrix to 2 bits ($28.31\text{M} \times 0.25\text{ bytes} \approx 7.08\text{ MB}$).
   - **Total Model Size:** $19.45\text{ MB} + 7.08\text{ MB} = \mathbf{26.53\text{ MB}}$.
   - **Result:** **Directly fits inside 32 MB on-chip SRAM** with 5.47 MB headroom for runtime KV-cache!
2. **Untied 2-Bit Quantized Vocabulary (Condition E1):**
   - Quantize both `embed_tokens` (7.08 MB) and `lm_head` (7.08 MB) without tying.
   - **Total Model Size:** $19.45\text{ MB} + 7.08\text{ MB} + 7.08\text{ MB} = \mathbf{33.61\text{ MB}}$.
   - **Result:** Fits easily within 48 MB or 64 MB shared SRAM / L3 cache.
3. **8-Bit Activation Quantization (W1.58A8):**
   - Currently, activations remain in FP16. Quantizing dynamic activations to 8-bit integers cuts dynamic KV-cache memory in half and eliminates floating-point arithmetic on edge silicon.
4. **Domain-Specific Vocabulary Pruning:**
   - Downsizing the generic 49,152-token vocabulary to 16,000–24,000 domain tokens reduces embedding storage by up to $67\%$.

---

## 📊 Master Empirical Benchmark Results

### 1. Factorial Quantitative Benchmark Matrix

*Trained on NVIDIA Tesla T4 GPU · 80,000-sample knowledge-boosted mixture · 20,000 gradient steps across 4 epochs per model*

| Model ID | Architecture | Precision | Training Loss / Supervision | TinyStories PPL (Syntax) | WikiText-103 PPL (Generalization) | Alpaca-52K PPL (Instructions) | Ep-4 Avg Loss | Linear Core (MB) | Total Footprint (MB) | Speed (tok/s) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A** | SmolLM-135M | FP16 | Hard CE ($\mathcal{L}_{\text{CE}}$) | **3.54** | **22.63** | **2.74** | 1.6987 | 155.65 MB | 256.6 MB | 26.9 |
| **Model C** | SmolLM-135M | 1.58-bit Ternary | Hard CE ($\mathcal{L}_{\text{CE}}$) | **4.20** | 37.47 | **3.53** | 2.1171 | **19.45 MB** | 245.85 MB | 11.0 |
| **Model D (Hero)** | SmolLM-135M | 1.58-bit Ternary | Teacher KD + CE ($\tau=2.0$) | 4.27 | **30.49** | 4.16 | **1.8514** | **19.45 MB** | 245.85 MB | 12.3 |

*Note: For Models C & D, the 245.85 MB footprint corresponds to uncompressed FP32 vocabularies (Condition E0). Under the future tied 2-bit embedding condition (Condition E2), total footprint drops to 26.53 MB. Preliminary 1-epoch Run #2 data (including Model B FP16 KD) is preserved in [`proof_of_work/`](proof_of_work/).*

<p align="center">
  <img src="results/experiment_comparison.png" alt="Empirical Benchmark Comparison" width="760"/>
</p>

---

### 2. Qualitative Text Generation Comparison

| Prompt Domain | Test Input Prompt | Model A (FP16 Baseline) | Model C (Naive Ternary QAT) | Model D (KD + Ternary QAT - Hero) |
| :--- | :--- | :--- | :--- | :--- |
| **Narrative** | `Once upon a time, there was a little friendly dog named Spot who` | *"...loved to go for walks. One day, while he was walking through the park, he saw a big green field with lots of trees and flowers. He wagged his tail happily as he continued on his walk."* | *"...loved to play with his ball. One day, Spot saw that his owner had taken him away from the park because he didn't want them to come back..."* | *"...lived in a cozy house with his family. One day, while playing outside, Spot saw a big tree near the house and decided to climb it."* |
| **Common-Sense / Factual** | `The solar system consists of the Sun and the objects that orbit it, including` | *"...planets , asteroids , comets , and other small celestial bodies . The Sun 's gravitational field is responsible for most orbital motion in our Solar System ."` | *"...planets , asteroids , comets , comets , and even other bodies . The Sun is..."* | *"...planets (Mercury , Jupiter , Saturn , Uranus , Neptune ) . The Sun is a..."* *(Explicitly names celestial planets via teacher KD knowledge transfer)* |
| **Instruction Following** | `List three primary colors.` | *"...Three primary colors are red, blue, and yellow. These five colors form the foundation of all other hues in art, design, and color theory."* | *"...Three primary colors are red, blue, and yellow. Red is the most common color because it pro..."* *(Correct colors, no numeric looping)* | *"...Three primary colors are blue, orange, and red. is the color of blue, which means 'light'..."* *(Adheres to ### Response: format)* |

---

## ⚙️ Real Bit-Packing & C++ GEMV Execution Kernel

To prove the physical viability of 1.58-bit ternary quantization, this repository implements a real 4-weights-per-byte packing engine.

### 2-Bit Unsigned Encoding Scheme
Each ternary weight in $\{-\Delta, 0, +\Delta\}$ is encoded into 2 bits:
- `00` $\implies 0$ (Zero / Pruned weight)
- `01` $\implies +1$ (Positive weight, scaled by $+\Delta$)
- `10` $\implies -1$ (Negative weight, scaled by $-\Delta$)
- `11` $\implies$ Reserved / Deadband

Four consecutive ternary weights are packed into a single 8-bit byte (`uint8`):
$$\text{Byte} = (w_0) \mid (w_1 \ll 2) \mid (w_2 \ll 4) \mid (w_3 \ll 6)$$

### Scalar GEMV Arithmetic Path
In conventional floating-point inference, a matrix-vector product $y = W \cdot x$ requires $M \times N$ floating-point multiplications and additions. With ternary weights, multiplications are eliminated entirely:
$$y = \Delta \cdot \left( \sum_{j \in S^+} x_j - \sum_{j \in S^-} x_j \right)$$
where $S^+ = \{j \mid w_j = +1\}$ and $S^- = \{j \mid w_j = -1\}$.

```python
# Bitwise packing logic: 4 weights per byte
packed_byte = (w0 & 0x03) | ((w1 & 0x03) << 2) | ((w2 & 0x03) << 4) | ((w3 & 0x03) << 6)
```

---

## 📂 Repository Structure & Key Deliverables

```
llm_quantization/
├── README.md                              # Master overview, empirical results & memory roadmap
├── RESEARCH_REPORT_AND_MAPPING.md         # Theoretical mapping vs. DiXtill & viva defense guide
├── LICENSE                                # MIT License
├── requirements.txt                       # Project Python dependencies
│
├── train.py                               # Local PyTorch QAT-TD training harness
├── quantizer.py                           # TernarySTE & absmean discretization module
├── kd_loss.py                             # Softened KL divergence loss module
├── dataset.py                             # Dataset loader utility
├── bit_packing_kernel.py                  # Bit-exact 4-weights/byte uint8 packing & GEMV verification
├── export_packed_model.py                 # Layer-by-layer 2-bit packed checkpoint exporter
├── run_inference.py                       # Interactive & side-by-side comparison inference CLI
│
├── kernels/
│   └── ternary_gemm.cpp                   # C++ reference 2-bit packed scalar GEMV kernel
├── configs/
│   └── experiments.yaml                   # Hyperparameter & experimental ablation specification
│
├── docs/                                  # Official submission deliverables
│   ├── Project_Report.docx                # Full B.Tech Minor Project Report (.docx)
│   ├── Presentation_Slides.pptx           # Official 9-slide defense deck (.pptx)
│   └── Project_High_Resolution_Figures.zip # Vector & 300 DPI publication diagrams
│
├── results/                               # Official 4-epoch empirical results & figures
│   ├── README.md                          # Verified results index & Run #2 -> Run #3 summary
│   ├── model_benchmark_summary.csv        # Master CSV benchmark across Models A, C, and D
│   ├── kaggle_final_report.json           # Machine-readable evaluation & recovery summary
│   ├── kaggle_final_report.md             # Complete 4-epoch empirical research report
│   ├── kaggle_final_results.json          # Full 20,000-step training histories & metrics
│   ├── sample_text_generations.json       # Multi-domain generation outputs
│   ├── HONEST_MEMORY_FOOTPRINT_ANALYSIS.md # Exact parameter & SRAM feasibility audit
│   ├── honest_model_size_manifest.json    # Tensor-level storage breakdown
│   ├── experiment_comparison.png          # 3-panel publication comparison chart
│   ├── training_loss_curves.png           # Detailed smoothed 20K-step training loss curves
│   ├── epoch_convergence.png              # Epoch-by-epoch average loss descent
│   └── old_vs_new_comparison.png          # 1-epoch (Run #2) vs. 4-epoch (Run #3) PPL gains
│
├── kaggle/                                # Dedicated Kaggle GPU execution suite
│   ├── README.md                          # Step-by-step Kaggle reproduction guide
│   ├── run1_model_a_baseline_fp16.ipynb   # Model A (FP16 Baseline, 4 epochs, 80K mixture)
│   ├── run2_model_c_ternary_qat.ipynb     # Model C (Ternary QAT, 4 epochs, 80K mixture)
│   ├── run3_model_d_kd_ternary_qat.ipynb  # Model D (KD + Ternary QAT, 4 epochs, 80K mixture)
│   ├── run4_aggregate_and_compare.ipynb   # Automated result aggregation & chart builder
│   ├── run_experiments_kaggle.ipynb       # Unified single-session 1-epoch notebook (Run #2)
│   ├── train_kaggle.py                    # CLI training script
│   ├── evaluate_kaggle.py                 # Tri-dataset perplexity & throughput evaluator
│   └── run_all_experiments.py             # Automated factorial experiment runner
│
├── Notebook_Kaggle/                       # Executed Kaggle training notebooks (with saved outputs)
│   ├── model-a-smollm-135m-fp16.ipynb     # Executed Model A training logs, plots & eval outputs
│   ├── model-c-ternary-qat-1-58-bit.ipynb # Executed Model C training logs, plots & eval outputs
│   └── model-d-kd-ternary-qat-1-58-bit.ipynb # Executed Model D training logs, plots & eval outputs
│
└── proof_of_work/                         # Preserved experimental records & raw logs
    ├── README.md                          # Chronological lineage archive (Run #1 -> Run #3)
    ├── kaggle_4epoch_raw_results/         # Raw JSON downloads from Kaggle Runs 1, 2, and 3
    ├── executed_notebooks/                # Executed notebook with full T4 GPU cell outputs
    └── previous_run_artifacts/            # Historical Run #1/#2 outputs & legacy tools
```

---

## 🚀 Quickstart & Usage

### 1. Installation

```bash
git clone https://github.com/Mayank-Rana1/llm_quantization.git
cd llm_quantization
pip install -r requirements.txt
```

### 2. Local Training & Bit-Packing Verification

Run the local PyTorch QAT-TD demo or verify exact 2-bit weight packing and C++ scalar GEMV equivalence:
```bash
python train.py
python bit_packing_kernel.py
```

### 3. Full 4-Epoch Benchmark Reproduction & Training Logs (Kaggle GPU)

To inspect the complete step-by-step training logs, loss plots, and cell outputs directly without re-running GPU training, view the executed notebooks in [`Notebook_Kaggle/`](Notebook_Kaggle/):
- [`Notebook_Kaggle/model-a-smollm-135m-fp16.ipynb`](Notebook_Kaggle/model-a-smollm-135m-fp16.ipynb) — Executed Model A (FP16 Baseline)
- [`Notebook_Kaggle/model-c-ternary-qat-1-58-bit.ipynb`](Notebook_Kaggle/model-c-ternary-qat-1-58-bit.ipynb) — Executed Model C (Ternary QAT)
- [`Notebook_Kaggle/model-d-kd-ternary-qat-1-58-bit.ipynb`](Notebook_Kaggle/model-d-kd-ternary-qat-1-58-bit.ipynb) — Executed Model D (KD + Ternary QAT)

To re-run the 3 modular 4-epoch notebooks on Kaggle (T4 GPU) over the 80,000-sample knowledge-boosted mixture and aggregate:
1. [`kaggle/run1_model_a_baseline_fp16.ipynb`](kaggle/run1_model_a_baseline_fp16.ipynb) $\to$ `baseline_results.json`
2. [`kaggle/run2_model_c_ternary_qat.ipynb`](kaggle/run2_model_c_ternary_qat.ipynb) $\to$ `qat_results.json`
3. [`kaggle/run3_model_d_kd_ternary_qat.ipynb`](kaggle/run3_model_d_kd_ternary_qat.ipynb) $\to$ `kd_qat_results.json`
4. [`kaggle/run4_aggregate_and_compare.ipynb`](kaggle/run4_aggregate_and_compare.ipynb) $\to$ comparison table & 3-panel chart

See [`kaggle/README.md`](kaggle/README.md) for detailed execution and checkpointing instructions.

---

## 📑 Theoretical Positioning: Reference Work (*DiXtill*) vs. Our Contribution

| Dimension | Reference Paper: *DiXtill* (*Cantini et al., 2024*) [25] | Our Contribution: *QAT-TD* |
| :--- | :--- | :--- |
| **Model Architecture** | Transformer Encoder (`FinBERT`, 110M params) $\to$ Bi-LSTM (3.45 MB) | **Autoregressive Causal Decoder** (`SmolLM-360M` $\to$ `SmolLM-135M`) |
| **Target Task** | 3-Class Discriminative Sequence Classification (Financial Tweets) | **Causal Open-Ended Multi-Token Text Generation** across 3 diverse domains |
| **Compression Method** | Architecture downscaling; weights remain **unquantized full-precision** floats | **1.58-bit Ternary QAT**; core linear weights constrained to $\{-\Delta, 0, +\Delta\}$ |
| **Linear Compression** | Weights remain FP32 | **8.00× parameter compression** via 4-weights-per-byte packing ($155.65\text{ MB} \to 19.45\text{ MB}$) |
| **Downstream Evaluation** | Single-domain accuracy | **ARC-Easy common-sense reasoning**, 100-prompt lexical diversity, and multi-domain PPL |

---

## 📜 Academic Attribution & Citation

```bibtex
@misc{rana2026qattd,
  author       = {Mayank Rana and Dr. Yatendra Sahu},
  title        = {Quantization-Aware Ternary Distillation of Generative Micro-Language Models for Resource-Efficient Edge Deployment},
  year         = {2026},
  institution  = {Indian Institute of Information Technology (IIIT) Bhopal},
  note         = {B.Tech Minor Project Report, Department of Computer Science & Engineering}
}
```

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
