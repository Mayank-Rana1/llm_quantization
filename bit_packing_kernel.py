"""
================================================================================
bit_packing_kernel.py - Real 2-Bit (1.58-Bit) Ternary Packing & GEMV Reference Kernel
================================================================================
Exact 2-bit unsigned encoding:
  00_2 (0) = Zero (0)
  01_2 (1) = Positive (+Delta)
  10_2 (2) = Negative (-Delta)
  11_2 (3) = Reserved / Deadband

Contains:
  1. Real 4-weights-per-byte bitwise packing (uint8)
  2. Byte-level unpacking and exact correctness testing
  3. Portable scalar packed GEMV reference kernel (multiplication-free integer addition)
  4. Memory footprint and compression manifest calculation
  5. Distinction between scalar reference vs. hardware-accelerated kernels (AVX2/NEON/bitnet.cpp)
================================================================================
"""

import time
import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Dict, Any


# Exact 2-bit unsigned encoding:
CODE_ZERO     = 0  # 00_2 ->  0
CODE_POSITIVE = 1  # 01_2 -> +Delta
CODE_NEGATIVE = 2  # 10_2 -> -Delta
CODE_RESERVED = 3  # 11_2 -> Reserved / Deadband


def pack_ternary_matrix(w_ternary: torch.Tensor, scale: float) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Packs a 2D ternary weight matrix into a contiguous uint8 array (4 weights per byte).
    
    Encoding:
      00 ->  0
      01 -> +Delta
      10 -> -Delta
      11 -> Reserved
    
    Args:
      w_ternary: Float tensor with values in {-scale, 0, +scale}
      scale: The scalar absmean Delta of the matrix
      
    Returns:
      packed_bytes: np.ndarray of dtype uint8, shape (out_features, in_features // 4)
      scale: float scalar Delta
      original_shape: (out_features, in_features)
    """
    out_features, in_features = w_ternary.shape
    if in_features % 4 != 0:
        raise ValueError(f"in_features ({in_features}) must be a multiple of 4 for 2-bit packing.")
        
    w_cpu = w_ternary.detach().cpu().numpy()
    
    # Discretize to {-1, 0, +1}
    half_scale = scale * 0.5
    w_discrete = np.zeros_like(w_cpu, dtype=np.int8)
    w_discrete[w_cpu > half_scale] = 1
    w_discrete[w_cpu < -half_scale] = -1
    
    # Map to 2-bit unsigned codes:
    # 0 -> CODE_ZERO (0), +1 -> CODE_POSITIVE (1), -1 -> CODE_NEGATIVE (2)
    w_codes = np.zeros_like(w_discrete, dtype=np.uint8)
    w_codes[w_discrete == 0] = CODE_ZERO
    w_codes[w_discrete == 1] = CODE_POSITIVE
    w_codes[w_discrete == -1] = CODE_NEGATIVE
    
    # Reshape to (out_features, in_features // 4, 4)
    w_reshaped = w_codes.reshape(out_features, in_features // 4, 4)
    
    # Bitwise shift and pack 4 weights into 1 byte:
    # byte = (w0 << 6) | (w1 << 4) | (w2 << 2) | w3
    packed_bytes = (
        (w_reshaped[:, :, 0] << 6) |
        (w_reshaped[:, :, 1] << 4) |
        (w_reshaped[:, :, 2] << 2) |
        w_reshaped[:, :, 3]
    ).astype(np.uint8)
    
    return packed_bytes, float(scale), (out_features, in_features)


def unpack_ternary_matrix(packed_bytes: np.ndarray, original_shape: Tuple[int, int]) -> np.ndarray:
    """
    Unpacks a 2-bit packed uint8 array back into integer matrix in {-1, 0, +1}.
    Decodes:
      00 ->  0
      01 -> +1
      10 -> -1
    """
    out_features, in_features = original_shape
    
    c0 = (packed_bytes >> 6) & 0x03
    c1 = (packed_bytes >> 4) & 0x03
    c2 = (packed_bytes >> 2) & 0x03
    c3 = packed_bytes & 0x03
    
    codes = np.stack([c0, c1, c2, c3], axis=-1).reshape(out_features, in_features)
    
    unpacked = np.zeros_like(codes, dtype=np.int8)
    unpacked[codes == CODE_POSITIVE] = 1
    unpacked[codes == CODE_NEGATIVE] = -1
    unpacked[codes == CODE_ZERO] = 0
    
    return unpacked


def scalar_packed_gemv_reference(x: np.ndarray, packed_bytes: np.ndarray, scale: float, original_shape: Tuple[int, int]) -> np.ndarray:
    """
    Portable scalar reference GEMV kernel executing multiplication-free ternary inference:
      y = Delta * [ sum_{w_j = +Delta} x_j - sum_{w_k = -Delta} x_k ]
      
    NOTE: This is a portable correctness reference, not hardware-optimized assembly.
    Hardware acceleration requires SIMD (AVX2 / ARM NEON) or specialized bitnet.cpp / NPU runtimes.
    """
    unpacked = unpack_ternary_matrix(packed_bytes, original_shape)
    pos_mask = (unpacked == 1).astype(np.float32)
    neg_mask = (unpacked == -1).astype(np.float32)
    
    # Pure additions / subtractions
    pos_acc = np.dot(x, pos_mask.T)
    neg_acc = np.dot(x, neg_mask.T)
    
    # Single scalar multiplication by Delta
    y = scale * (pos_acc - neg_acc)
    return y


def run_correctness_and_benchmark(in_features: int = 576, out_features: int = 576, iterations: int = 50) -> Dict[str, Any]:
    """
    Tests packing/unpacking round-trip correctness and benchmarks portable reference GEMV.
    """
    torch.manual_seed(42)
    w_raw = torch.randn(out_features, in_features, dtype=torch.float32)
    scale = float(w_raw.abs().mean())
    threshold = 0.7 * scale
    
    # Discretize weights
    w_ternary = torch.where(
        w_raw > threshold, torch.tensor(scale),
        torch.where(w_raw < -threshold, torch.tensor(-scale), torch.zeros_like(w_raw))
    )
    
    # Pack weights
    t0 = time.perf_counter()
    packed_bytes, scale_val, orig_shape = pack_ternary_matrix(w_ternary, scale)
    pack_time_ms = (time.perf_counter() - t0) * 1000.0
    
    # Unpack weights and verify exact round-trip
    unpacked_int = unpack_ternary_matrix(packed_bytes, orig_shape)
    w_reconstructed = unpacked_int.astype(np.float32) * scale_val
    reconstruction_error = float(np.max(np.abs(w_ternary.numpy() - w_reconstructed)))
    assert reconstruction_error < 1e-6, f"Roundtrip error too high: {reconstruction_error}"
    
    # Input vector
    x = np.random.randn(1, in_features).astype(np.float32)
    
    # Standard FP32 GEMV
    w_fp32 = w_ternary.numpy()
    for _ in range(5):
        _ = np.dot(x, w_fp32.T)
    t0 = time.perf_counter()
    for _ in range(iterations):
        y_fp32 = np.dot(x, w_fp32.T)
    t_fp32_ms = ((time.perf_counter() - t0) / iterations) * 1000.0
    
    # Portable Scalar Reference GEMV
    for _ in range(5):
        _ = scalar_packed_gemv_reference(x, packed_bytes, scale_val, orig_shape)
    t0 = time.perf_counter()
    for _ in range(iterations):
        y_ternary = scalar_packed_gemv_reference(x, packed_bytes, scale_val, orig_shape)
    t_ref_ms = ((time.perf_counter() - t0) / iterations) * 1000.0
    
    max_numerical_diff = float(np.max(np.abs(y_fp32 - y_ternary)))
    
    fp32_bytes = out_features * in_features * 4
    fp16_bytes = out_features * in_features * 2
    packed_bytes_size = packed_bytes.nbytes + 4  # packed uint8 + 4-byte float32 scale
    
    return {
        "dimensions": f"{out_features}x{in_features}",
        "roundtrip_exact": reconstruction_error < 1e-6,
        "max_reconstruction_diff": reconstruction_error,
        "numerical_max_error": max_numerical_diff,
        "fp32_bytes": fp32_bytes,
        "fp16_bytes": fp16_bytes,
        "packed_bytes": packed_bytes_size,
        "linear_weight_compression_vs_fp16": round(fp16_bytes / packed_bytes_size, 2),
        "linear_weight_compression_vs_fp32": round(fp32_bytes / packed_bytes_size, 2),
        "pack_time_ms": round(pack_time_ms, 3),
        "fp32_gemv_ms": round(t_fp32_ms, 4),
        "scalar_ref_gemv_ms": round(t_ref_ms, 4)
    }


if __name__ == "__main__":
    print("=" * 75)
    print("BitNet b1.58 Ternary Packing & Scalar GEMV Reference Benchmark")
    print("Encoding: 00=Zero, 01=Positive, 10=Negative, 11=Reserved")
    print("=" * 75)
    res = run_correctness_and_benchmark(576, 576)
    for k, v in res.items():
        print(f"  {k:35s}: {v}")
    print("=" * 75)
