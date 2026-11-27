# Honest Memory Footprint & Edge SRAM Feasibility Audit

### Rigorous Architectural Breakdown for SmolLM-135M
- **Core Linear Transformer Parameters:** 77,824,000 (~77.8M)
- **Token Embeddings (`embed_tokens`):** 49,152 x 576 = 28,311,552 (~28.31M)
- **LM Head (`lm_head`):** 49,152 x 576 = 28,311,552 (~28.31M)

| Configuration | Core (MB) | Embed (MB) | Head (MB) | Total (MB) | Fits 32MB SRAM? | Fits 64MB SRAM? | Honest Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Full FP32 Baseline (Untied)** | 296.88 | 108.0 | 108.0 | **512.88** | ❌ NO | ❌ NO | Requires 128 MB or 256 MB DRAM. Does NOT fit in 32 MB / 64 MB SRAM. |
| **Standard FP16 Baseline (Untied)** | 148.44 | 54.0 | 54.0 | **256.44** | ❌ NO | ❌ NO | Requires 128 MB or 256 MB DRAM. Does NOT fit in 32 MB / 64 MB SRAM. |
| **Present QAT Setup (Model C/D: 2-bit Core, FP32 Untied Embeddings & Head)** | 18.55 | 108.0 | 108.0 | **234.55** | ❌ NO | ❌ NO | Requires 128 MB or 256 MB DRAM. Does NOT fit in 32 MB / 64 MB SRAM. |
| **Practical Edge Artifact (2-bit Core, Tied FP16 Embeddings)** | 18.55 | 54.0 | 0.0 | **72.55** | ❌ NO | ❌ NO | Requires 128 MB or 256 MB DRAM. Does NOT fit in 32 MB / 64 MB SRAM. |
| **Fully Quantized 2-bit (Core + Embeddings + Head Quantized, Untied)** | 18.55 | 6.75 | 6.75 | **32.05** | ❌ NO | ✅ YES | Requires 64 MB SRAM or shared system SRAM. |
| **Fully Quantized 2-bit & Tied (Core + Tied Embeddings 2-bit)** | 18.55 | 6.75 | 0.0 | **25.3** | ✅ YES | ✅ YES | Fits directly in 32 MB on-chip ultra-low-power SRAM. |


### Critical Engineering Conclusion
1. **The 32.1 MB Claim Correction:** The present configuration (Models C & D) keeps `embed_tokens` and `lm_head` in uncompressed FP32, requiring **245.85 MB** total parameter storage. It **does NOT** fit in 32 MB or 64 MB SRAM.
2. **Core Compute Feasibility:** The 77.8M linear transformer core in 2-bit packing requires **19.45 MB**, which *does* fit into on-chip cache/SRAM during matrix operations.
3. **Path to 32 MB SRAM:** To fit the entire model package within 32 MB SRAM, embeddings and the LM head must either be tied and quantized to 2-bit (**26.53 MB**), or quantized untied (**33.61 MB** fitting in 64 MB SRAM).
