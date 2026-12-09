// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_SRC_PREFIX_BUILD_H_
#define CUJPEGXL_SRC_PREFIX_BUILD_H_

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>

namespace cujpegxl {

struct AcClustering;
bool build_scan_prefix(AcClustering* model, unsigned* table, cudaStream_t stream);

// Fixed byte stride reserved for each DcGroup header blob in the device blob
// buffers. Both header blobs (VarDCTDC modular header, AcMetadata modular header)
// are only a handful of bytes; this bounds them with wide margin so the parallel
// per-group emitters can write at a static offset without a prefix sum. The
// consuming dc_encode_groups reads exactly blob_pre_bits/blob_mid_bits, so the
// padding between blobs is never emitted.
constexpr std::size_t DC_BLOB_STRIDE = 1536;

struct DcPrefixFragment {
    std::uint32_t words[DC_BLOB_STRIDE / 4];
    std::uint32_t length;
    std::uint32_t alphabet;
};

// On-device DcGroup header-blob build. Per Dc group, from the group's eight DC
// histograms `d_dc_hist` (64 symbols each, num_dc_groups * 2 * HISTOGRAM_STRIDE
// uint32, device), AcMetadata histogram `d_am_hist` (num_dc_groups *
// HISTOGRAM_STRIDE uint32, device) and first-block count `d_fbc`, emits the two
// header blobs into `d_blob_pre` / `d_blob_mid` at offset g * DC_BLOB_STRIDE
// (offsets into `d_blob_pre_off` / `d_blob_mid_off`, bit lengths into
// `d_blob_pre_bits` / `d_blob_mid_bits`), the DC prefix codes into `d_dc_depth` /
// `d_dc_bits` (the layout of `d_dc_hist`) and the AcMetadata ones into
// `d_am_depth` / `d_am_bits` (that of `d_am_hist`). `fragments` (2 + 8 *
// num_dc_groups, device) holds the fixed tree headers, written when
// `initialize_headers`, then the group's codes; `qf` is unused. The format is
// bitstream::build_fixed_dc_group_blobs's. All work is enqueued on `stream`.
// Deterministic. Returns false on a CUDA error.
bool build_dc_group_blobs_device(std::size_t width, std::size_t height, DcPrefixFragment* fragments,
                                 bool initialize_headers, const std::int32_t* qf,
                                 const std::uint32_t* d_dc_hist, const std::uint32_t* d_am_hist,
                                 const std::size_t* d_fbc, std::uint8_t* d_dc_depth,
                                 std::uint16_t* d_dc_bits, std::uint8_t* d_am_depth,
                                 std::uint16_t* d_am_bits, std::uint8_t* d_blob_pre,
                                 std::uint32_t* d_blob_pre_off, std::uint32_t* d_blob_pre_bits,
                                 std::uint8_t* d_blob_mid, std::uint32_t* d_blob_mid_off,
                                 std::uint32_t* d_blob_mid_bits, cudaStream_t stream);

}  // namespace cujpegxl

#endif  // CUJPEGXL_SRC_PREFIX_BUILD_H_
