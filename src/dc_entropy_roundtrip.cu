// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "dc_entropy_roundtrip.h"

#include <algorithm>
#include <cstddef>
#include <numeric>

#include <cuda_runtime.h>

#include "entropy.h"
#include "prefix_build.h"

namespace cujpegxl {
namespace {

// The DC prefix codes of a group (the leaves of the fixed DC tree), as
// build_dc_group_blobs_device builds them: AC_CONTEXT_ALPHABET symbols each, at
// 2 * AC_HISTOGRAM_SIZE per group.
constexpr std::size_t DC_CODES_PER_GROUP{8};
static_assert(DC_CODES_PER_GROUP * AC_CONTEXT_ALPHABET == 2 * AC_HISTOGRAM_SIZE);

template <typename T>
bool upload(const std::vector<T>& host, T** device) {
    if (host.empty()) {
        *device = nullptr;
        return true;
    }
    if (cudaMalloc(device, host.size() * sizeof(T)) != cudaSuccess) {
        return false;
    }
    return cudaMemcpy(*device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice) ==
           cudaSuccess;
}

}  // namespace

bool dc_encode_device(const std::vector<std::int32_t>& dc, const std::vector<std::int8_t>& acs,
                      const std::vector<std::int8_t>& ytox_map,
                      const std::vector<std::int8_t>& ytob_map,
                      const std::vector<std::int32_t>& quant_field, std::size_t width,
                      std::size_t height, std::size_t out_capacity, DcDeviceResult& out) {
    const std::size_t num_groups{dc_num_groups(width, height)};
    const std::size_t code_span{num_groups * AC_HISTOGRAM_SIZE};

    std::int32_t* d_dc{nullptr};
    std::int8_t* d_acs{nullptr};
    std::int8_t* d_mx{nullptr};
    std::int8_t* d_mb{nullptr};
    std::int32_t* d_qf{nullptr};
    DcPrefixFragment* d_fragments{nullptr};
    std::uint8_t* d_dc_depth{nullptr};
    std::uint16_t* d_dc_bits{nullptr};
    std::uint8_t* d_am_depth{nullptr};
    std::uint16_t* d_am_bits{nullptr};
    std::uint8_t* d_pre{nullptr};
    std::uint32_t* d_pre_off{nullptr};
    std::uint32_t* d_pre_bits{nullptr};
    std::uint8_t* d_mid{nullptr};
    std::uint32_t* d_mid_off{nullptr};
    std::uint32_t* d_mid_bits{nullptr};
    std::uint32_t* d_hist{nullptr};
    std::uint8_t* d_stats_scratch{nullptr};
    std::size_t* d_fb_pos{nullptr};
    std::size_t* d_fbc{nullptr};
    std::uint32_t* d_sizes{nullptr};
    std::uint32_t* d_offsets{nullptr};
    std::uint8_t* d_scratch{nullptr};
    std::uint8_t* d_out{nullptr};

    // Sized as frame_encoder.cu sizes them: the two header fragments and
    // DC_CODES_PER_GROUP code fragments per group, two code spans of DC codes and
    // histograms, then one of AcMetadata ones.
    bool ok{upload(dc, &d_dc) && upload(acs, &d_acs) && upload(ytox_map, &d_mx) &&
            upload(ytob_map, &d_mb) && upload(quant_field, &d_qf) &&
            cudaMalloc(&d_fragments, (2 + DC_CODES_PER_GROUP * num_groups) *
                                         sizeof(DcPrefixFragment)) == cudaSuccess &&
            cudaMalloc(&d_dc_depth, 2 * code_span) == cudaSuccess &&
            cudaMalloc(&d_dc_bits, 2 * code_span * sizeof(std::uint16_t)) == cudaSuccess &&
            cudaMalloc(&d_am_depth, code_span) == cudaSuccess &&
            cudaMalloc(&d_am_bits, code_span * sizeof(std::uint16_t)) == cudaSuccess &&
            cudaMalloc(&d_pre, num_groups * DC_BLOB_STRIDE) == cudaSuccess &&
            cudaMalloc(&d_pre_off, num_groups * sizeof(std::uint32_t)) == cudaSuccess &&
            cudaMalloc(&d_pre_bits, num_groups * sizeof(std::uint32_t)) == cudaSuccess &&
            cudaMalloc(&d_mid, num_groups * DC_BLOB_STRIDE) == cudaSuccess &&
            cudaMalloc(&d_mid_off, num_groups * sizeof(std::uint32_t)) == cudaSuccess &&
            cudaMalloc(&d_mid_bits, num_groups * sizeof(std::uint32_t)) == cudaSuccess &&
            cudaMalloc(&d_hist, 3 * code_span * sizeof(std::uint32_t)) == cudaSuccess &&
            cudaMalloc(&d_stats_scratch, dc_group_stats_scratch_bytes(width, height)) ==
                cudaSuccess &&
            cudaMalloc(&d_fb_pos, num_groups * DC_FIRST_BLOCK_STRIDE * sizeof(std::size_t)) ==
                cudaSuccess &&
            cudaMalloc(&d_fbc, num_groups * sizeof(std::size_t)) == cudaSuccess &&
            cudaMalloc(&d_sizes, num_groups * sizeof(std::uint32_t)) == cudaSuccess &&
            cudaMalloc(&d_offsets, num_groups * sizeof(std::uint32_t)) == cudaSuccess &&
            cudaMalloc(&d_scratch, dc_encode_scratch_bytes(width, height)) == cudaSuccess &&
            cudaMalloc(&d_out, out_capacity) == cudaSuccess &&
            cudaMemset(d_out, DC_OUT_SENTINEL, out_capacity) == cudaSuccess};

    ok = ok && dc_group_stats(d_dc, d_qf, d_acs, d_mx, d_mb, width, height, d_stats_scratch, d_hist,
                              d_fb_pos, d_fbc, nullptr);
    ok = ok && build_dc_group_blobs_device(width, height, d_fragments, true, d_qf, d_hist,
                                           d_hist + 2 * code_span, d_fbc, d_dc_depth, d_dc_bits,
                                           d_am_depth, d_am_bits, d_pre, d_pre_off, d_pre_bits,
                                           d_mid, d_mid_off, d_mid_bits, nullptr);
    ok = ok && dc_encode_groups(d_dc, width, height, d_qf, d_acs, d_mx, d_mb, d_fb_pos, d_fbc,
                                d_dc_depth, d_dc_bits, d_am_depth, d_am_bits, d_pre, d_pre_off,
                                d_pre_bits, d_mid, d_mid_off, d_mid_bits, d_scratch, d_out,
                                out_capacity, d_sizes, d_offsets, nullptr);

    if (ok) {
        std::vector<std::uint32_t> flat(3 * code_span, 0);
        out.group_sizes.assign(num_groups, 0);
        out.group_offsets.assign(num_groups, 0);
        ok = cudaMemcpy(flat.data(), d_hist, flat.size() * sizeof(std::uint32_t),
                        cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(out.group_sizes.data(), d_sizes, num_groups * sizeof(std::uint32_t),
                        cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(out.group_offsets.data(), d_offsets, num_groups * sizeof(std::uint32_t),
                        cudaMemcpyDeviceToHost) == cudaSuccess;
        const std::size_t total_bytes{
            std::accumulate(out.group_sizes.begin(), out.group_sizes.end(), std::size_t{0})};
        if (ok) {
            out.stream.assign(std::min(total_bytes, out_capacity), 0);
            ok = cudaMemcpy(out.stream.data(), d_out, out.stream.size(), cudaMemcpyDeviceToHost) ==
                 cudaSuccess;
        }
        if (ok) {
            out.histograms.assign(num_groups, {});
            out.acmeta_histograms.assign(num_groups, {});
            for (std::size_t g{0}; g < num_groups; ++g) {
                out.histograms[g].assign(flat.begin() + 2 * g * AC_HISTOGRAM_SIZE,
                                         flat.begin() + 2 * (g + 1) * AC_HISTOGRAM_SIZE);
                out.acmeta_histograms[g].assign(
                    flat.begin() + (2 * num_groups + g) * AC_HISTOGRAM_SIZE,
                    flat.begin() + (2 * num_groups + g + 1) * AC_HISTOGRAM_SIZE);
            }
        }
    }

    cudaFree(d_dc);
    cudaFree(d_acs);
    cudaFree(d_mx);
    cudaFree(d_mb);
    cudaFree(d_qf);
    cudaFree(d_fragments);
    cudaFree(d_dc_depth);
    cudaFree(d_dc_bits);
    cudaFree(d_am_depth);
    cudaFree(d_am_bits);
    cudaFree(d_pre);
    cudaFree(d_pre_off);
    cudaFree(d_pre_bits);
    cudaFree(d_mid);
    cudaFree(d_mid_off);
    cudaFree(d_mid_bits);
    cudaFree(d_hist);
    cudaFree(d_stats_scratch);
    cudaFree(d_fb_pos);
    cudaFree(d_fbc);
    cudaFree(d_sizes);
    cudaFree(d_offsets);
    cudaFree(d_scratch);
    cudaFree(d_out);
    return ok;
}

}  // namespace cujpegxl
