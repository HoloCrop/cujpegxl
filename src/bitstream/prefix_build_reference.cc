// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "prefix_build_reference.h"

#include <algorithm>
#include <iterator>

#include "bit_writer.h"
#include "frame_assembly.h"
#include "histogram_writer.h"
#include "hybrid_uint.h"
#include "serialize_impl.h"
#include "src/vardct_layout.h"

namespace cujpegxl::bitstream {

DcGroupBlobs build_dc_group_blobs(std::size_t width, std::size_t height,
                                  const std::uint32_t* dc_histograms,
                                  const std::uint32_t* acmeta_histograms,
                                  const std::size_t* first_block_counts) {
    const std::size_t bw{width / 8};
    const std::size_t bh{height / 8};
    const std::size_t xdg{(bw + DC_GROUP_BLOCKS - 1) / DC_GROUP_BLOCKS};
    const std::size_t num_groups{dc_group_count(width, height)};

    DcGroupBlobs out{};
    out.dc_depth.assign(num_groups * HISTOGRAM_STRIDE, 0);
    out.dc_bits.assign(num_groups * HISTOGRAM_STRIDE, 0);
    out.acmeta_depth.assign(num_groups * HISTOGRAM_STRIDE, 0);
    out.acmeta_bits.assign(num_groups * HISTOGRAM_STRIDE, 0);
    out.blob_pre_off.assign(num_groups, 0);
    out.blob_pre_bits.assign(num_groups, 0);
    out.blob_mid_off.assign(num_groups, 0);
    out.blob_mid_bits.assign(num_groups, 0);

    for (std::size_t g{0}; g < num_groups; ++g) {
        const std::size_t gx{g % xdg};
        const std::size_t gy{g / xdg};
        const std::size_t dgw{std::min(DC_GROUP_BLOCKS, bw - gx * DC_GROUP_BLOCKS)};
        const std::size_t dgh{std::min(DC_GROUP_BLOCKS, bh - gy * DC_GROUP_BLOCKS)};
        const std::size_t total_blocks{dgw * dgh};
        const std::size_t count{first_block_counts == nullptr ? total_blocks
                                                              : first_block_counts[g]};

        BitWriter pre{};
        detail::serialize_dc_pre(pre, dc_histograms + g * HISTOGRAM_STRIDE,
                                 out.dc_depth.data() + g * HISTOGRAM_STRIDE,
                                 out.dc_bits.data() + g * HISTOGRAM_STRIDE);
        out.blob_pre_off[g] = static_cast<std::uint32_t>(out.blob_pre.size());
        out.blob_pre_bits[g] = static_cast<std::uint32_t>(pre.bits_written());
        const std::vector<std::uint8_t>& pre_bytes{pre.bytes()};
        out.blob_pre.insert(out.blob_pre.end(), pre_bytes.begin(), pre_bytes.end());

        BitWriter mid{};
        detail::serialize_dc_mid(mid, acmeta_histograms + g * HISTOGRAM_STRIDE, total_blocks, count,
                                 out.acmeta_depth.data() + g * HISTOGRAM_STRIDE,
                                 out.acmeta_bits.data() + g * HISTOGRAM_STRIDE);
        out.blob_mid_off[g] = static_cast<std::uint32_t>(out.blob_mid.size());
        out.blob_mid_bits[g] = static_cast<std::uint32_t>(mid.bits_written());
        const std::vector<std::uint8_t>& mid_bytes{mid.bytes()};
        out.blob_mid.insert(out.blob_mid.end(), mid_bytes.begin(), mid_bytes.end());
    }
    return out;
}

namespace {

// The DC prefix codes of a group, one per cluster of the fixed DC tree.
constexpr std::size_t FIXED_DC_CODES{8};
constexpr std::size_t FIXED_DC_ALPHABET{64};
static_assert(FIXED_DC_CODES * FIXED_DC_ALPHABET == 2 * HISTOGRAM_STRIDE);

// The fixed trees and context maps of prefix_build.cu's fixed_dc_headers.
detail::TreeTokens fixed_dc_tree() {
    return detail::TreeTokens{
        {1, 0, 5,  8,  11, 12, 12, 14, 6, 6, 13, 14, 11, 13, 0,  5,  0,  0,  0, 12, 15, 0, 2, 0,
         0, 0, 0,  3,  0,  0,  0,  0,  5, 0, 0,  0,  13, 15, 12, 14, 13, 14, 0, 3,  0,  0, 0, 0,
         5, 0, 0,  0,  0,  5,  0,  0,  0, 0, 5,  0,  0,  0,  0,  5,  0,  0,  0, 12, 15, 0, 5, 0,
         0, 0, 13, 15, 0,  3,  0,  0,  0, 0, 5,  0,  0,  0,  0,  5,  0,  0,  0, 0,  5,  0, 0, 0},
        96};
}
constexpr std::uint8_t FIXED_DC_CONTEXT_MAP[]{3, 1, 0, 7, 2, 3, 6, 7, 5, 7, 4, 5, 6, 7};

// Channel > 2 (EPF), then channel > 1 (ACS+QF), then row > 0 (QF).
detail::TreeTokens fixed_acmeta_tree() {
    detail::TreeTokens tree{{1, 4}, 2};
    detail::append_leaf(tree, DC_PREDICTOR_ZERO);
    for (std::uint32_t token : {1, 2, 3, 0}) {
        tree.values[tree.count++] = token;
    }
    for (int leaf{0}; leaf < 3; ++leaf) {
        detail::append_leaf(tree, DC_PREDICTOR_ZERO);
    }
    return tree;
}
constexpr std::uint8_t FIXED_ACMETA_CONTEXT_MAP[]{0, 0, 1, 0};

// lz77 off, `context_map`, prefix codes, a default uint config per cluster.
void write_fixed_histograms_head(BitWriter& w, const std::uint8_t* context_map,
                                 std::size_t num_contexts, std::size_t num_clusters) {
    w.write(1, 0);
    detail::write_simple_context_map(w, context_map, num_contexts, num_clusters);
    w.write(1, 1);
    for (std::size_t c{0}; c < num_clusters; ++c) {
        detail::encode_uint_config(w, HybridUintConfig{}, detail::PREFIX_MAX_BITS);
    }
}

// The prefix code of `histogram[0, length)`, none if length <= 1.
void write_code(BitWriter& w, const std::uint32_t* histogram, std::size_t length,
                std::uint8_t* depth, std::uint16_t* bits) {
    if (length > 1) {
        detail::build_and_store_huffman_tree(histogram, length, depth, bits, w);
    }
}

void append_blob(const BitWriter& w, std::size_t g, std::vector<std::uint8_t>& blob,
                 std::vector<std::uint32_t>& offsets, std::vector<std::uint32_t>& bit_counts) {
    offsets[g] = static_cast<std::uint32_t>(blob.size());
    bit_counts[g] = static_cast<std::uint32_t>(w.bits_written());
    const std::vector<std::uint8_t>& bytes{w.bytes()};
    blob.insert(blob.end(), bytes.begin(), bytes.end());
}

}  // namespace

DcGroupBlobs build_fixed_dc_group_blobs(std::size_t width, std::size_t height,
                                        const std::uint32_t* dc_histograms,
                                        const std::uint32_t* acmeta_histograms,
                                        const std::size_t* first_block_counts) {
    const std::size_t bw{width / 8};
    const std::size_t bh{height / 8};
    const std::size_t xdg{(bw + DC_GROUP_BLOCKS - 1) / DC_GROUP_BLOCKS};
    const std::size_t num_groups{dc_group_count(width, height)};
    constexpr std::size_t DC_STRIDE{FIXED_DC_CODES * FIXED_DC_ALPHABET};

    DcGroupBlobs out{};
    out.dc_depth.assign(num_groups * DC_STRIDE, 0);
    out.dc_bits.assign(num_groups * DC_STRIDE, 0);
    out.acmeta_depth.assign(num_groups * HISTOGRAM_STRIDE, 0);
    out.acmeta_bits.assign(num_groups * HISTOGRAM_STRIDE, 0);
    out.blob_pre_off.assign(num_groups, 0);
    out.blob_pre_bits.assign(num_groups, 0);
    out.blob_mid_off.assign(num_groups, 0);
    out.blob_mid_bits.assign(num_groups, 0);

    for (std::size_t g{0}; g < num_groups; ++g) {
        const std::size_t gx{g % xdg};
        const std::size_t gy{g / xdg};
        const std::size_t dgw{std::min(DC_GROUP_BLOCKS, bw - gx * DC_GROUP_BLOCKS)};
        const std::size_t dgh{std::min(DC_GROUP_BLOCKS, bh - gy * DC_GROUP_BLOCKS)};

        BitWriter pre{};
        write_bits(pre, 2, 0);  // DecodeVarDCTDC extra_precision = 0
        detail::write_modular_tree(pre, fixed_dc_tree());
        write_fixed_histograms_head(pre, FIXED_DC_CONTEXT_MAP, std::size(FIXED_DC_CONTEXT_MAP),
                                    FIXED_DC_CODES);
        const std::uint32_t* const dc_hist{dc_histograms + g * DC_STRIDE};
        std::size_t lengths[FIXED_DC_CODES]{};
        for (std::size_t c{0}; c < FIXED_DC_CODES; ++c) {
            lengths[c] = detail::alphabet_size(dc_hist + c * FIXED_DC_ALPHABET, FIXED_DC_ALPHABET);
            detail::store_var_len_uint16(pre, lengths[c] - 1);
        }
        for (std::size_t c{0}; c < FIXED_DC_CODES; ++c) {
            const std::size_t at{g * DC_STRIDE + c * FIXED_DC_ALPHABET};
            write_code(pre, dc_hist + c * FIXED_DC_ALPHABET, lengths[c], out.dc_depth.data() + at,
                       out.dc_bits.data() + at);
        }
        append_blob(pre, g, out.blob_pre, out.blob_pre_off, out.blob_pre_bits);

        BitWriter mid{};
        write_bits(mid, detail::ceil_log2_nonzero(dgw * dgh),
                   static_cast<std::uint32_t>(first_block_counts[g] - 1));  // AcMetadata count
        detail::write_modular_tree(mid, fixed_acmeta_tree());
        write_fixed_histograms_head(mid, FIXED_ACMETA_CONTEXT_MAP,
                                    std::size(FIXED_ACMETA_CONTEXT_MAP), 2);
        // The first cluster only codes zeros.
        const std::uint32_t* const meta_hist{acmeta_histograms + g * HISTOGRAM_STRIDE};
        const std::size_t meta_length{detail::alphabet_size(meta_hist, HISTOGRAM_STRIDE)};
        detail::store_var_len_uint16(mid, 0);
        detail::store_var_len_uint16(mid, meta_length - 1);
        write_code(mid, meta_hist, meta_length, out.acmeta_depth.data() + g * HISTOGRAM_STRIDE,
                   out.acmeta_bits.data() + g * HISTOGRAM_STRIDE);
        append_blob(mid, g, out.blob_mid, out.blob_mid_off, out.blob_mid_bits);
    }
    return out;
}

}  // namespace cujpegxl::bitstream
