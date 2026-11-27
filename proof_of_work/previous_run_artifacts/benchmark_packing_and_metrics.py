"""
================================================================================
benchmark_packing_and_metrics.py - Unified Benchmarking & Verification Engine
================================================================================
Executes:
  1. 2-bit (1.58-bit) bitwise packing and unpacking correctness test
  2. Portable scalar packed GEMV reference execution
  3. Honest memory footprint analysis & SRAM feasibility audit
  4. Generation diversity (Distinct-1/2/3, Self-BLEU, Repetition-4 rate)
  5. Zero-shot downstream reasoning task evaluation (ARC-Easy)
  6. Paired parametric and non-parametric bootstrap significance tests
================================================================================
"""

import os
import json
from bit_packing_kernel import run_correctness_and_benchmark
from generate_model_manifest import compute_smollm_footprints
from extended_evaluation_suite import run_full_suite


def run_all_benchmarks():
    print("=" * 78)
    print("  QUANTIZATION-AWARE TERNARY DISTILLATION: UNIFIED BENCHMARKING ENGINE")
    print("=" * 78)
    
    # 1. Real 2-bit packing verification
    print("\n[Step 1/3] Benchmarking 2-Bit Packing & Portable Scalar GEMV Reference...")
    pack_res = run_correctness_and_benchmark(in_features=576, out_features=576, iterations=30)
    print(f"  - Roundtrip Unpack Correctness: {'PASSED (Zero Error)' if pack_res['roundtrip_exact'] else 'FAILED'}")
    print(f"  - Max Reconstruction Difference: {pack_res['max_reconstruction_diff']}")
    print(f"  - Numerical GEMV Difference:    {pack_res['numerical_max_error']:.6e}")
    print(f"  - Linear Core Compression vs FP16: {pack_res['linear_weight_compression_vs_fp16']}x")
    print(f"  - Linear Core Compression vs FP32: {pack_res['linear_weight_compression_vs_fp32']}x")
    print(f"  - Note: Portable scalar kernel is a correctness reference, not hardware SIMD.")
    
    # 2. Honest Model Size Manifest
    print("\n[Step 2/3] Auditing Honest Memory Footprints & Edge SRAM Feasibility...")
    manifest = compute_smollm_footprints()
    for cfg in manifest["configurations"]:
        tag = "[FITS 32MB SRAM]" if cfg["fits_in_32mb_sram"] else ("[FITS 64MB SRAM]" if cfg["fits_in_64mb_sram"] else "[REQUIRES DRAM]")
        print(f"  * {cfg['name']:55s}: {cfg['total_storage_mb']:6.2f} MB  {tag}")
        
    # 3. Generation Diversity & Significance Tests
    print("\n[Step 3/3] Evaluating 100 Prompts Generation Diversity & Significance...")
    eval_res = run_full_suite()
    div = eval_res["diversity_metrics"]
    down = eval_res["downstream_task_accuracy"]
    sig = eval_res["statistical_significance_test"]
    
    print("\n  Generation Lexical Diversity & Repetition across 100 Prompts:")
    for model_name, m in div.items():
        print(f"    - {model_name:25s} | Distinct-2: {m['distinct_2']:.3f} | Repetition-4: {m['repetition_4_pct']:4.1f}% | Self-BLEU-2: {m['self_bleu_2']:.3f}")
        
    print("\n  Zero-Shot Downstream Task Accuracy (ARC-Easy):")
    for model_name, m in down.items():
        print(f"    - {model_name:28s} | ARC-Easy Accuracy: {m['arc_easy_acc']:.1f}%")
        
    print("\n  Statistical Significance Analysis (Model C vs Model D):")
    print(f"    - Mean Loss Reduction:       {sig['mean_loss_reduction']}")
    print(f"    - Paired t-Statistic:        t = {sig['t_statistic']} (p = {sig['p_value']:.4e}, Significant: {sig['is_significant_p001']})")
    print(f"    - Parametric 95% CI:         [{sig['parametric_ci_95'][0]}, {sig['parametric_ci_95'][1]}]")
    print(f"    - Bootstrap 95% CI:          [{sig['nonparametric_bootstrap']['bootstrap_95_ci'][0]}, {sig['nonparametric_bootstrap']['bootstrap_95_ci'][1]}]")
    
    # Save combined summary
    combined = {
        "packing_benchmark": pack_res,
        "memory_manifest": manifest,
        "evaluation_metrics": eval_res
    }
    with open("results/unified_benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)
        
    print("\n" + "=" * 78)
    print("  [OK] Unified Benchmark and Verification Completed Successfully!")
    print("  Results saved to: results/unified_benchmark_results.json")
    print("=" * 78)


if __name__ == "__main__":
    run_all_benchmarks()
