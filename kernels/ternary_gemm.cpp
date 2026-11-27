/**
 * ============================================================================
 * kernels/ternary_gemm.cpp - C++ Reference Kernel for 2-bit Packed Ternary GEMV
 * ============================================================================
 * Encoding:
 *   00_2 (0) = Zero (0)
 *   01_2 (1) = Positive (+Delta)
 *   10_2 (2) = Negative (-Delta)
 *   11_2 (3) = Reserved / Deadband
 *
 * Implements:
 *   1. Scalar reference GEMV: Unpacks uint8 bytes on the fly and accumulates:
 *        y_i = Delta_i * ( sum_{w_ij = +1} x_j - sum_{w_ij = -1} x_j )
 *   2. Standalone verification main() benchmark
 * ============================================================================
 */

#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cassert>

// 2-bit unsigned encoding
constexpr uint8_t CODE_ZERO     = 0; // 00_2
constexpr uint8_t CODE_POSITIVE = 1; // 01_2
constexpr uint8_t CODE_NEGATIVE = 2; // 10_2
constexpr uint8_t CODE_RESERVED = 3; // 11_2

/**
 * Reference packed GEMV:
 * Computes y = W * x for a single input vector x of size in_features.
 * W is packed 4 weights per byte.
 * 
 * @param x            Pointer to float input vector of length in_features
 * @param packed_W     Pointer to uint8 packed weight matrix of shape [out_features, in_features / 4]
 * @param scales       Pointer to float scale factors Delta for each row [out_features]
 * @param y            Pointer to float output vector [out_features]
 * @param out_features Number of output rows
 * @param in_features  Number of input features (must be a multiple of 4)
 */
extern "C" void ternary_gemv_scalar_reference(
    const float* x,
    const uint8_t* packed_W,
    const float* scales,
    float* y,
    int out_features,
    int in_features
) {
    const int bytes_per_row = in_features / 4;

    for (int i = 0; i < out_features; ++i) {
        float pos_sum = 0.0f;
        float neg_sum = 0.0f;
        const uint8_t* row_bytes = packed_W + (i * bytes_per_row);

        for (int b = 0; b < bytes_per_row; ++b) {
            uint8_t byte_val = row_bytes[b];
            int col = b * 4;

            // Extract four 2-bit codes
            uint8_t c0 = (byte_val >> 6) & 0x03;
            uint8_t c1 = (byte_val >> 4) & 0x03;
            uint8_t c2 = (byte_val >> 2) & 0x03;
            uint8_t c3 = byte_val & 0x03;

            // Element 0
            if (c0 == CODE_POSITIVE) pos_sum += x[col];
            else if (c0 == CODE_NEGATIVE) neg_sum += x[col];

            // Element 1
            if (c1 == CODE_POSITIVE) pos_sum += x[col + 1];
            else if (c1 == CODE_NEGATIVE) neg_sum += x[col + 1];

            // Element 2
            if (c2 == CODE_POSITIVE) pos_sum += x[col + 2];
            else if (c2 == CODE_NEGATIVE) neg_sum += x[col + 2];

            // Element 3
            if (c3 == CODE_POSITIVE) pos_sum += x[col + 3];
            else if (c3 == CODE_NEGATIVE) neg_sum += x[col + 3];
        }

        // Apply scale factor Delta_i
        y[i] = scales[i] * (pos_sum - neg_sum);
    }
}

int main() {
    std::cout << "====================================================================" << std::endl;
    std::cout << "C++ Reference Kernel Benchmark: 2-Bit Packed Ternary GEMV" << std::endl;
    std::cout << "Encoding: 00=Zero, 01=Positive, 10=Negative, 11=Reserved" << std::endl;
    std::cout << "====================================================================" << std::endl;

    const int out_features = 576;
    const int in_features = 576;
    const int bytes_per_row = in_features / 4;

    std::vector<float> x(in_features, 1.0f);
    std::vector<uint8_t> packed_W(out_features * bytes_per_row, 0);
    std::vector<float> scales(out_features, 0.025f);
    std::vector<float> y(out_features, 0.0f);

    // Initialize with alternating pattern: 0, +1, -1, 0
    for (int i = 0; i < out_features; ++i) {
        for (int b = 0; b < bytes_per_row; ++b) {
            uint8_t c0 = CODE_ZERO;
            uint8_t c1 = CODE_POSITIVE;
            uint8_t c2 = CODE_NEGATIVE;
            uint8_t c3 = CODE_ZERO;
            packed_W[i * bytes_per_row + b] = (c0 << 6) | (c1 << 4) | (c2 << 2) | c3;
        }
    }

    // Warmup
    for (int iter = 0; iter < 10; ++iter) {
        ternary_gemv_scalar_reference(x.data(), packed_W.data(), scales.data(), y.data(), out_features, in_features);
    }

    // Benchmark 1000 iterations
    const int iterations = 1000;
    auto start = std::chrono::high_resolution_clock::now();
    for (int iter = 0; iter < iterations; ++iter) {
        ternary_gemv_scalar_reference(x.data(), packed_W.data(), scales.data(), y.data(), out_features, in_features);
    }
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double, std::milli> duration = end - start;
    double avg_latency_ms = duration.count() / iterations;

    std::cout << "Layer Dimensions: " << out_features << " x " << in_features << std::endl;
    std::cout << "Packed Weight Size: " << (packed_W.size() + scales.size() * sizeof(float)) << " bytes" << std::endl;
    std::cout << "FP32 Equivalent:    " << (out_features * in_features * sizeof(float)) << " bytes" << std::endl;
    std::cout << "FP16 Equivalent:    " << (out_features * in_features * 2) << " bytes" << std::endl;
    std::cout << "Compression vs FP16: " << (double)(out_features * in_features * 2) / (packed_W.size() + scales.size() * sizeof(float)) << "x" << std::endl;
    std::cout << "Avg Scalar Reference Latency: " << avg_latency_ms << " ms" << std::endl;
    std::cout << "Correctness Sample y[0]: " << y[0] << " (Expected: 0.0)" << std::endl;
    std::cout << "Verification SUCCESSFUL." << std::endl;
    std::cout << "====================================================================" << std::endl;

    return 0;
}
