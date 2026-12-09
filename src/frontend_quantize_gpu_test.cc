// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "frontend_quantize.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "coeff_order.h"
#include "coeff_order_reference.h"
#include "quant_calibration.h"
#include "round_to_int.h"
#include "vardct_layout.h"

namespace cujpegxl {
namespace {

constexpr std::size_t WIDTH = 136;
constexpr std::size_t HEIGHT = 120;
constexpr std::size_t BW = WIDTH / 8;
constexpr std::size_t BH = HEIGHT / 8;
constexpr std::size_t CPLANE = BW * BH * COEFFS_PER_BLOCK;
constexpr std::size_t NBLK = BW * BH;

// FP16 DCT8 coefficients with a chroma signal correlated with luma, over a
// block grid that ends in partial 64x64 tiles on both axes and in an odd block
// column.
struct Frame {
    std::vector<__half> coeffs;
    std::vector<std::int8_t> acs;
};

Frame make_frame() {
    Frame f{};
    f.coeffs.assign(3 * CPLANE, __float2half(0.0f));
    f.acs.assign(BW * BH, 8);

    std::mt19937 rng{5};
    std::normal_distribution<float> nd{0.0f, 0.03f};
    for (std::size_t slot{0}; slot < CPLANE; ++slot) {
        const float yv{nd(rng)};
        f.coeffs[CPLANE + slot] = __float2half(yv);                       // Y
        f.coeffs[slot] = __float2half(0.4f * yv + 0.3f * nd(rng));        // Cb ~ corr
        f.coeffs[2 * CPLANE + slot] = __float2half(yv + 0.2f * nd(rng));  // Cr ~ corr
    }
    return f;
}

constexpr std::size_t CMW = (BW + 7) / 8;
constexpr std::size_t CMH = (BH + 7) / 8;
constexpr std::int32_t QUANT_FIELD = 40;

QuantCalibration test_calibration() {
    return calibrate_quant(initial_quant_dc(1.0f), K_AC_QUANT, 0.0f);
}

// Chroma is 4:2:2: only the even block columns code chroma AC.
bool codes_ac(std::size_t c, std::size_t bx) {
    return c == 1 || bx % 2 == 0;
}

struct Quantized {
    std::vector<std::int8_t> ytox_map;
    std::vector<std::int8_t> ytob_map;
    std::vector<std::int16_t> ac;
    std::vector<std::int32_t> dc;
    std::vector<std::int32_t> nz_exact;
    std::vector<std::int32_t> nz_grid;
    CoeffOrderStats order_stats;
};

template <typename T>
T* upload(const std::vector<T>& host) {
    T* device{nullptr};
    cudaMalloc(&device, host.size() * sizeof(T));
    cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice);
    return device;
}

template <typename T>
std::vector<T> download(const T* device, std::size_t count) {
    std::vector<T> host(count);
    cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost);
    return host;
}

// Runs quantize_residual on `f` with a uniform quant field under
// test_calibration(). The AC planes start zeroed, so the chroma AC of the odd
// block columns, which the quantizer does not write, reads as zero.
[[nodiscard]] bool quantize(const Frame& f, Quantized& out) {
    __half* d_coeffs{upload(f.coeffs)};
    std::int8_t* d_acs{upload(f.acs)};
    std::int32_t* d_qf{upload(std::vector<std::int32_t>(NBLK, QUANT_FIELD))};
    QuantCalibration* d_calibration{upload(std::vector<QuantCalibration>{test_calibration()})};
    std::int8_t* d_mx{upload(std::vector<std::int8_t>(CMW * CMH, 1))};
    std::int8_t* d_mb{upload(std::vector<std::int8_t>(CMW * CMH, 1))};
    std::int16_t* d_ac{upload(std::vector<std::int16_t>(3 * CPLANE, 0))};
    std::int32_t* d_dc{nullptr};
    std::int32_t* d_nz_exact{nullptr};
    std::int32_t* d_nz_grid{upload(std::vector<std::int32_t>(3 * NBLK, 0))};
    CoeffOrderStats* d_order_stats{nullptr};
    cudaMalloc(&d_dc, 3 * NBLK * sizeof(std::int32_t));
    cudaMalloc(&d_nz_exact, 3 * NBLK * sizeof(std::int32_t));
    cudaMalloc(&d_order_stats, sizeof(CoeffOrderStats));

    const bool ok{quantize_residual(d_coeffs, d_acs, d_qf, d_calibration, WIDTH, HEIGHT, d_mx, d_mb,
                                    d_ac, d_dc, d_nz_exact, d_nz_grid, d_order_stats, nullptr)};
    out.ytox_map = download(d_mx, CMW * CMH);
    out.ytob_map = download(d_mb, CMW * CMH);
    out.ac = download(d_ac, 3 * CPLANE);
    out.dc = download(d_dc, 3 * NBLK);
    out.nz_exact = download(d_nz_exact, 3 * NBLK);
    out.nz_grid = download(d_nz_grid, 3 * NBLK);
    out.order_stats = download(d_order_stats, 1)[0];

    cudaFree(d_coeffs);
    cudaFree(d_acs);
    cudaFree(d_mx);
    cudaFree(d_mb);
    cudaFree(d_qf);
    cudaFree(d_calibration);
    cudaFree(d_ac);
    cudaFree(d_dc);
    cudaFree(d_nz_exact);
    cudaFree(d_nz_grid);
    cudaFree(d_order_stats);
    return ok && cudaDeviceSynchronize() == cudaSuccess;
}

// libjxl's per-quadrant thresholds: Y {0.56, 0.62}, X/B {0.58, 0.62} lowered by
// 0.00744 per covered block from 4 covered blocks, floored at 0.5.
TEST(FrontendQuantize, DeadzoneThresholdsMatchLibjxl) {
    EXPECT_FLOAT_EQ(ac_deadzone(8, 1).threshold(3 * 8 + 3), 0.56f);
    EXPECT_FLOAT_EQ(ac_deadzone(8, 1).threshold(3 * 8 + 4), 0.62f);
    EXPECT_FLOAT_EQ(ac_deadzone(8, 1).threshold(4 * 8 + 3), 0.62f);
    EXPECT_FLOAT_EQ(ac_deadzone(32, 1).threshold(15 * 32 + 15), 0.56f);
    EXPECT_FLOAT_EQ(ac_deadzone(32, 1).threshold(31 * 32 + 31), 0.62f);
    EXPECT_FLOAT_EQ(ac_deadzone(8, 0).threshold(1), 0.58f);
    EXPECT_FLOAT_EQ(ac_deadzone(8, 2).threshold(7 * 8 + 7), 0.62f);
    EXPECT_FLOAT_EQ(ac_deadzone(16, 0).threshold(7 * 16 + 7), 0.58f - 4 * 0.00744f);
    EXPECT_FLOAT_EQ(ac_deadzone(16, 2).threshold(8 * 16 + 7), 0.62f - 4 * 0.00744f);
    EXPECT_FLOAT_EQ(ac_deadzone(32, 0).threshold(15 * 32 + 15), 0.5f);
    EXPECT_FLOAT_EQ(ac_deadzone(32, 2).threshold(15 * 32 + 16), 0.62f - 16 * 0.00744f);
}

// The chroma AC is quantized directly, not as a residual of luma, so every
// tile's chroma-from-luma maps are zero, the partial edge tiles included.
TEST(FrontendQuantize, QuantizeResidualClearsCflMaps) {
    Quantized q{};
    ASSERT_TRUE(quantize(make_frame(), q));
    EXPECT_EQ(q.ytox_map, std::vector<std::int8_t>(CMW * CMH, 0));
    EXPECT_EQ(q.ytob_map, std::vector<std::int8_t>(CMW * CMH, 0));
}

// Each block's DC of every channel is its DCT8 DC coefficient under the DC
// quantizer, rounded half to even, with no base correlation.
TEST(FrontendQuantize, QuantizeResidualQuantizesDc) {
    const Frame f{make_frame()};
    Quantized q{};
    ASSERT_TRUE(quantize(f, q));

    const QuantCalibration cal{test_calibration()};
    const float dc_scale{cal.global_scale_float * static_cast<float>(cal.quant_dc)};
    for (std::size_t c{0}; c < 3; ++c) {
        for (std::size_t block{0}; block < NBLK; ++block) {
            if (!codes_ac(c, block % BW)) {
                continue;
            }
            const float coefficient{__half2float(f.coeffs[c * CPLANE + block * COEFFS_PER_BLOCK])};
            EXPECT_EQ(q.dc[c * NBLK + block],
                      round_to_int(coefficient * (DC_INV_QUANT[c] * dc_scale)))
                << "channel " << c << " block " << block;
        }
    }
}

// Each quantized AC coefficient is zero or has the sign of its source
// coefficient; the DC slot of the AC planes is zero.
TEST(FrontendQuantize, QuantizeResidualKeepsAcSigns) {
    const Frame f{make_frame()};
    Quantized q{};
    ASSERT_TRUE(quantize(f, q));

    std::size_t nonzero[3]{};
    for (std::size_t slot{0}; slot < 3 * CPLANE; ++slot) {
        const std::int16_t value{q.ac[slot]};
        if (slot % COEFFS_PER_BLOCK == 0) {
            EXPECT_EQ(value, 0) << "slot " << slot;
            continue;
        }
        const float source{__half2float(f.coeffs[slot])};
        EXPECT_TRUE(value == 0 || (value > 0) == (source > 0.0f))
            << "slot " << slot << ": " << value << " from " << source;
        nonzero[slot / CPLANE] += value != 0 ? 1 : 0;
    }
    for (std::size_t c{0}; c < 3; ++c) {
        EXPECT_GT(nonzero[c], 0u) << "channel " << c;
    }
}

// Each block's non-zero count covers its quantized AC, with the block's
// entropy context above the low 16 bits of `nz_exact`, and the grid holds the
// count itself; a chroma block that codes no AC counts none.
TEST(FrontendQuantize, QuantizeResidualCountsNonzeros) {
    const Frame f{make_frame()};
    Quantized q{};
    ASSERT_TRUE(quantize(f, q));

    std::size_t nonzero_blocks{0};
    for (std::size_t c{0}; c < 3; ++c) {
        for (std::size_t block{0}; block < NBLK; ++block) {
            std::int32_t count{0};
            for (std::size_t k{0}; k < COEFFS_PER_BLOCK; ++k) {
                count += q.ac[c * CPLANE + block * COEFFS_PER_BLOCK + k] != 0 ? 1 : 0;
            }
            if (!codes_ac(c, block % BW)) {
                EXPECT_EQ(count, 0) << "channel " << c << " block " << block;
            }
            nonzero_blocks += count != 0 ? 1 : 0;
            EXPECT_EQ(q.nz_exact[c * NBLK + block] & 0xFFFF, count)
                << "channel " << c << " block " << block;
            EXPECT_EQ(q.nz_grid[c * NBLK + block], count) << "channel " << c << " block " << block;
        }
    }
    EXPECT_GT(nonzero_blocks, 0u);
}

// The order statistics count every block and every non-zero quantized AC
// coefficient per channel and position.
TEST(FrontendQuantize, QuantizeResidualCountsOrderStatistics) {
    const Frame f{make_frame()};
    Quantized q{};
    ASSERT_TRUE(quantize(f, q));
    const std::vector<std::int32_t> ac(q.ac.begin(), q.ac.end());
    const CoeffOrderStats expected{coeff_order_stats_reference(
        {ac.data(), ac.data() + CPLANE, ac.data() + 2 * CPLANE}, f.acs.data(), BW, BH)};
    EXPECT_EQ(std::vector<std::uint32_t>(std::begin(q.order_stats.blocks),
                                         std::end(q.order_stats.blocks)),
              std::vector<std::uint32_t>(std::begin(expected.blocks), std::end(expected.blocks)));
    EXPECT_EQ(
        std::vector<std::uint32_t>(std::begin(q.order_stats.nonzeros),
                                   std::end(q.order_stats.nonzeros)),
        std::vector<std::uint32_t>(std::begin(expected.nonzeros), std::end(expected.nonzeros)));
    EXPECT_GT(expected.blocks[coeff_order_side_index(8)], 0u);
}

}  // namespace
}  // namespace cujpegxl
