// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Checks that repeated runs of the device DcGroup entropy coder are identical
// and that an over-capacity output buffer is left untouched. The DcGroup bytes
// are checked end to end, decoded by libjxl, in frame_encoder_gpu_test and
// cujpegxl_encode_gpu_test.

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "dc_entropy_roundtrip.h"
#include "src/vardct_layout.h"

namespace cujpegxl {
namespace {

// The inputs of the DcGroup coder for a frame of `width` x `height` pixels:
// quantized DC per channel at block resolution, the per-block transform signal
// and the per-64x64 CfL factors.
struct DcFrame {
    std::size_t width{0};
    std::size_t height{0};
    std::uint32_t raw_quant_field{1};
    std::array<std::vector<std::int32_t>, 3> dc{};
    std::vector<std::int8_t> acs{};
    std::vector<std::int8_t> ytox_map{};
    std::vector<std::int8_t> ytob_map{};
};

constexpr std::size_t OUT_CAPACITY{std::size_t{1} << 22};

DcFrame make_frame(std::size_t w, std::size_t h, std::uint32_t raw_quant_field) {
    DcFrame fc{};
    fc.width = w;
    fc.height = h;
    fc.raw_quant_field = raw_quant_field;
    const std::size_t blocks{(w / 8) * (h / 8)};
    for (int c{0}; c < 3; ++c) {
        fc.dc[c].assign(blocks, 0);
    }
    return fc;
}

// Deterministic DC pattern spanning small and large magnitudes so the hybrid
// split (raw trailing bits) and multi-bit prefix codes are exercised per group.
void fill_dc_pattern(DcFrame& fc) {
    const std::size_t bw{fc.width / 8};
    const std::size_t bh{fc.height / 8};
    for (std::size_t by{0}; by < bh; ++by) {
        for (std::size_t bx{0}; bx < bw; ++bx) {
            const std::size_t block{by * bw + bx};
            fc.dc[0][block] = static_cast<std::int32_t>((bx * 3 + by) % 517) - 258;
            fc.dc[1][block] = static_cast<std::int32_t>((bx + by * 2) % 41) - 20;
            fc.dc[2][block] = static_cast<std::int32_t>((bx + by) % 7) - 3;
        }
    }
}

std::vector<std::int32_t> compact_dc(const DcFrame& fc) {
    const std::size_t blocks{(fc.width / 8) * (fc.height / 8)};
    std::vector<std::int32_t> dc(3 * blocks, 0);
    for (int c{0}; c < 3; ++c) {
        for (std::size_t b{0}; b < blocks; ++b) {
            dc[static_cast<std::size_t>(c) * blocks + b] = fc.dc[c][b];
        }
    }
    return dc;
}

void set_first_block(DcFrame& fc, std::size_t bw, int side, std::size_t bx,
                     std::size_t by) {
    const std::size_t s{static_cast<std::size_t>(side) / 8};
    for (std::size_t dy{0}; dy < s; ++dy) {
        for (std::size_t dx{0}; dx < s; ++dx) {
            fc.acs[(by + dy) * bw + (bx + dx)] =
                (dy == 0 && dx == 0) ? static_cast<std::int8_t>(side) : ACS_COVERED;
        }
    }
}

DcFrame make_mixed_dc_frame(std::size_t w, std::size_t h) {
    DcFrame fc{make_frame(w, h, 32)};
    const std::size_t bw{w / 8};
    const std::size_t bh{h / 8};
    fc.acs.assign(bw * bh, 8);
    set_first_block(fc, bw, 32, 0, 0);
    set_first_block(fc, bw, 16, 4, 0);
    set_first_block(fc, bw, 16, 0, 4);
    fill_dc_pattern(fc);
    const std::size_t cmw{(bw + 7) / 8};
    const std::size_t cmh{(bh + 7) / 8};
    fc.ytox_map.assign(cmw * cmh, 0);
    fc.ytob_map.assign(cmw * cmh, 0);
    for (std::size_t i{0}; i < cmw * cmh; ++i) {
        fc.ytox_map[i] = static_cast<std::int8_t>((i % 13) - 6);
        fc.ytob_map[i] = static_cast<std::int8_t>((i % 9) - 4);
    }
    return fc;
}

TEST(DcEntropyGpu, Deterministic) {
    const DcFrame fc{make_mixed_dc_frame(2560, 256)};
    const std::size_t blocks{(fc.width / 8) * (fc.height / 8)};
    const std::vector<std::int32_t> quant_field(blocks,
                                                static_cast<std::int32_t>(fc.raw_quant_field));

    DcDeviceResult a{};
    DcDeviceResult b{};
    ASSERT_TRUE(dc_encode_device(compact_dc(fc), fc.acs, fc.ytox_map, fc.ytob_map, quant_field,
                                 fc.width, fc.height, OUT_CAPACITY, a));
    ASSERT_TRUE(dc_encode_device(compact_dc(fc), fc.acs, fc.ytox_map, fc.ytob_map, quant_field,
                                 fc.width, fc.height, OUT_CAPACITY, b));
    EXPECT_EQ(a.stream, b.stream);
    EXPECT_EQ(a.group_sizes, b.group_sizes);
    EXPECT_EQ(a.group_offsets, b.group_offsets);
}

TEST(DcEntropyGpu, OverCapacityLeavesOutputUntouched) {
    const DcFrame fc{make_mixed_dc_frame(2560, 256)};
    const std::size_t blocks{(fc.width / 8) * (fc.height / 8)};
    const std::vector<std::int32_t> quant_field(blocks,
                                                static_cast<std::int32_t>(fc.raw_quant_field));

    DcDeviceResult fits{};
    ASSERT_TRUE(dc_encode_device(compact_dc(fc), fc.acs, fc.ytox_map, fc.ytob_map, quant_field,
                                 fc.width, fc.height, OUT_CAPACITY, fits));
    const std::size_t short_capacity{fits.stream.size() - 1};
    DcDeviceResult over{};
    ASSERT_TRUE(dc_encode_device(compact_dc(fc), fc.acs, fc.ytox_map, fc.ytob_map, quant_field,
                                 fc.width, fc.height, short_capacity, over));
    EXPECT_EQ(over.group_sizes, fits.group_sizes);
    EXPECT_EQ(over.stream, std::vector<std::uint8_t>(short_capacity, DC_OUT_SENTINEL));
}

}  // namespace
}  // namespace cujpegxl
