// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_SRC_DC_ENTROPY_ROUNDTRIP_H_
#define CUJPEGXL_SRC_DC_ENTROPY_ROUNDTRIP_H_

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cujpegxl {

// Test-only host-vector wrapper around the device DcGroup chain of
// frame_encoder.cu: uploads the quantized coefficients, runs dc_group_stats,
// build_dc_group_blobs_device and dc_encode_groups, and downloads the per-group
// histograms and the concatenated byte-aligned sections.
struct DcDeviceResult {
    // Per group, the histograms of the DC tree's eight leaves, 64 symbols each.
    std::vector<std::vector<std::uint32_t>> histograms{};
    std::vector<std::vector<std::uint32_t>> acmeta_histograms{};  // per group AcMetadata
    std::vector<std::uint32_t> group_sizes{};
    std::vector<std::uint32_t> group_offsets{};
    std::vector<std::uint8_t> stream{};  // concatenated byte-aligned DcGroup sections
};

constexpr std::uint8_t DC_OUT_SENTINEL = 0xA5;

// `dc` is the compact per-block DC (3*blocks, channel-major X, Y, B),
// `acs`/`ytox_map`/`ytob_map` the transform + CfL signals, `quant_field` the
// per-block quant field. The device output buffer of `out_capacity` bytes
// starts filled with DC_OUT_SENTINEL; when the sections exceed it, `stream`
// receives the whole buffer instead.
bool dc_encode_device(const std::vector<std::int32_t>& dc, const std::vector<std::int8_t>& acs,
                      const std::vector<std::int8_t>& ytox_map,
                      const std::vector<std::int8_t>& ytob_map,
                      const std::vector<std::int32_t>& quant_field, std::size_t width,
                      std::size_t height, std::size_t out_capacity, DcDeviceResult& out);

}  // namespace cujpegxl

#endif  // CUJPEGXL_SRC_DC_ENTROPY_ROUNDTRIP_H_
