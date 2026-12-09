// SPDX-License-Identifier: BSD-3-Clause

// Codes random AC token streams on the device with the AcGlobal code of their
// histograms: code_token_streams_device must place every stream's bytes, one
// stream after another, exactly as the host reference coder writes them.

#include "token_coding.h"

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include "src/ac_clustering.h"
#include "src/ac_context.h"
#include "src/bitstream/ans.h"
#include "src/bitstream/frame_assembly.h"
#include "src/bitstream/hybrid_uint.h"
#include "src/bitstream/token_stream.h"
#include "src/bitstream/token_stream_reference.h"
#include "src/coeff_order.h"

namespace cujpegxl {
namespace {

using bitstream::AcGlobalBuilder;
using bitstream::HybridUintConfig;
using bitstream::TOKEN_ROW_SIZE;
using bitstream::TokenCode;
using bitstream::TokenStream;

struct Token {
    std::uint32_t context;
    std::uint32_t value;
};

std::uint32_t test_cluster(std::uint32_t context) {
    return context % AC_MAX_CLUSTERS;
}

// The streams laid out as ac_pack_tokens leaves them on the device.
struct Streams {
    std::vector<std::uint16_t> entries;
    std::vector<std::uint64_t> raw;
    // num + 1 token offsets, num + 1 raw word offsets, num raw bit counts
    std::vector<std::uint32_t> layout;
    std::vector<TokenStream> streams;
    AcClustering clustering;
};

Streams prepare(const std::vector<std::vector<Token>>& tokens) {
    const HybridUintConfig config{};
    const std::size_t n{tokens.size()};
    Streams s{};
    s.clustering.num_clusters = AC_MAX_CLUSTERS;
    for (std::uint32_t context{0}; context < AC_NUM_CONTEXTS; ++context) {
        s.clustering.context_map[context] = static_cast<std::uint8_t>(test_cluster(context));
    }
    s.layout.assign(3 * n + 2, 0);
    std::uint32_t* offsets{s.layout.data()};
    std::uint32_t* raw_offsets{offsets + n + 1};
    std::uint32_t* raw_bit_counts{raw_offsets + n + 1};
    for (std::size_t i{0}; i < n; ++i) {
        offsets[i] = static_cast<std::uint32_t>(s.entries.size());
        raw_offsets[i] = static_cast<std::uint32_t>(s.raw.size());
        std::uint64_t raw_bits{0};
        s.raw.push_back(0);
        for (const Token& t : tokens[i]) {
            std::uint32_t symbol{}, nbits{}, bits{};
            config.encode(t.value, symbol, nbits, bits);
            const std::uint32_t cluster{test_cluster(t.context)};
            ++s.clustering.histograms[cluster * AC_CONTEXT_ALPHABET + symbol];
            s.entries.push_back(static_cast<std::uint16_t>(cluster * TOKEN_ROW_SIZE + symbol));
            for (std::uint32_t b{0}; b < nbits; ++b, ++raw_bits) {
                if (raw_bits % 64 == 0 && raw_bits != 0) {
                    s.raw.push_back(0);
                }
                s.raw.back() |= static_cast<std::uint64_t>((bits >> b) & 1) << (raw_bits % 64);
            }
        }
        // The word after the last one holding raw bits is readable.
        s.raw.push_back(0);
        raw_bit_counts[i] = static_cast<std::uint32_t>(raw_bits);
    }
    offsets[n] = static_cast<std::uint32_t>(s.entries.size());
    raw_offsets[n] = static_cast<std::uint32_t>(s.raw.size());
    for (std::size_t i{0}; i < n; ++i) {
        s.streams.push_back(TokenStream{s.entries.data() + offsets[i], offsets[i + 1] - offsets[i],
                                        s.raw.data() + raw_offsets[i], raw_bit_counts[i]});
    }
    return s;
}

template <typename T>
T* upload(const std::vector<T>& host) {
    T* device{nullptr};
    EXPECT_EQ(cudaMalloc(&device, host.size() * sizeof(T) + 8), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice),
              cudaSuccess);
    return device;
}

// Codes the streams on the device: their placed bytes, and the bytes after them.
std::vector<std::uint8_t> code_on_device(const TokenCode& code, const Streams& s,
                                         std::size_t padding) {
    const std::size_t n{s.streams.size()};
    std::vector<std::size_t> slot_end{};
    std::size_t words{0};
    for (const TokenStream& stream : s.streams) {
        words += bitstream::coded_stream_capacity_words(stream);
        slot_end.push_back(words);
    }
    void* allocations[9]{
        upload(code.ans), upload(code.reverse_map), upload(code.prefix), upload(s.entries),
        upload(s.raw),    upload(s.layout),         upload(slot_end)};
    const std::vector<std::uint8_t> sentinel(8 * words + padding, 0xA5);
    auto* const out{upload(sentinel)};
    std::uint64_t* slot_words{nullptr};
    DeviceCodedStream* coded{nullptr};
    std::uint32_t* sizes{nullptr};
    EXPECT_EQ(cudaMalloc(&slot_words, words * 8 + 8), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&coded, n * sizeof(DeviceCodedStream) + 8), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&sizes, n * sizeof(std::uint32_t) + 8), cudaSuccess);
    const DeviceTokenCode device_code{
        code.use_prefix_code, static_cast<const bitstream::AnsEntryCode*>(allocations[0]),
        static_cast<const std::uint16_t*>(allocations[1]),
        static_cast<const bitstream::PrefixEntryCode*>(allocations[2]),
        static_cast<std::uint32_t>(code.reverse_map.size() / bitstream::ANS_TAB_SIZE)};
    const DeviceTokenStreams streams{static_cast<const std::uint16_t*>(allocations[3]),
                                     static_cast<const std::uint64_t*>(allocations[4]),
                                     static_cast<const std::uint32_t*>(allocations[5]),
                                     static_cast<std::uint32_t>(n)};
    EXPECT_TRUE(code_token_streams_device(device_code, streams,
                                          static_cast<const std::size_t*>(allocations[6]),
                                          slot_words, coded, sizes, out, nullptr));
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<std::uint32_t> host_sizes(n);
    std::vector<std::uint8_t> placed(sentinel.size());
    EXPECT_EQ(
        cudaMemcpy(host_sizes.data(), sizes, n * sizeof(std::uint32_t), cudaMemcpyDeviceToHost),
        cudaSuccess);
    EXPECT_EQ(cudaMemcpy(placed.data(), out, placed.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    allocations[7] = out;
    allocations[8] = slot_words;
    for (void* p : allocations) {
        cudaFree(p);
    }
    cudaFree(coded);
    cudaFree(sizes);
    std::size_t total{0};
    for (std::uint32_t size : host_sizes) {
        total += size;
    }
    for (std::size_t b{total}; b < placed.size(); ++b) {
        EXPECT_EQ(placed[b], 0xA5) << "placement wrote past the streams at byte " << b;
    }
    placed.resize(total);
    return placed;
}

// `scramble` shuffles each cluster's reverse map: its runs then overflow the coder's shared
// memory, which falls back to the map itself. The streams no longer decode, but must still
// match the reference.
void check_streams(const std::vector<std::vector<Token>>& tokens, bool expect_prefix,
                   bool scramble = false) {
    const Streams s{prepare(tokens)};
    TokenCode code{};
    const CoeffOrders natural{};
    AcGlobalBuilder builder{s.clustering, natural, s.streams.size(), code};
    builder.build_context_map();
    builder.build_coeff_orders();
    for (std::size_t c{builder.num_clusters()}; c > 0; --c) {
        builder.build_cluster(c - 1);
    }
    builder.finish();
    ASSERT_EQ(code.use_prefix_code, expect_prefix);
    if (scramble) {
        std::mt19937 rng{5};
        for (auto c{code.reverse_map.begin()}; c != code.reverse_map.end();
             c += bitstream::ANS_TAB_SIZE) {
            std::shuffle(c, c + bitstream::ANS_TAB_SIZE, rng);
        }
    }

    std::vector<std::uint8_t> expected{};
    for (const TokenStream& stream : s.streams) {
        const std::vector<std::uint8_t> bytes{bitstream::code_token_stream_reference(code, stream)};
        expected.insert(expected.end(), bytes.begin(), bytes.end());
    }
    EXPECT_EQ(code_on_device(code, s, 64), expected);
}

// Mostly small values, as AC tokens are, with a tail up to 16 bits: the most raw bits an AC token
// has.
std::vector<std::vector<Token>> random_tokens(std::uint32_t seed, std::size_t num_streams,
                                              std::size_t max_tokens) {
    std::mt19937 rng{seed};
    std::vector<std::vector<Token>> tokens(num_streams);
    for (std::vector<Token>& stream : tokens) {
        const std::size_t n{rng() % (max_tokens + 1)};
        for (std::size_t i{0}; i < n; ++i) {
            const std::uint32_t context{static_cast<std::uint32_t>(rng() % AC_NUM_CONTEXTS)};
            const std::uint32_t magnitude{rng() % 16 == 0 ? 16u : 3u};
            stream.push_back(Token{context, static_cast<std::uint32_t>(rng() % (1u << magnitude))});
        }
    }
    return tokens;
}

TEST(TokenCoding, AnsStreamsMatchReference) {
    check_streams(random_tokens(7, 40, 3000), false);
}

TEST(TokenCoding, AnsStreamsWithoutRunsMatchReference) {
    check_streams(random_tokens(9, 12, 2000), false, true);
}

TEST(TokenCoding, AnsWithEmptyTinyAndWholeChunkStreams) {
    std::vector<std::vector<Token>> tokens{random_tokens(11, 12, 2000)};
    tokens[3].clear();
    tokens[5].resize(1);
    // Streams of whole chunks of the coder's warps: 128 tokens each
    tokens[7].resize(std::min<std::size_t>(tokens[7].size(), 256));
    tokens.push_back(random_tokens(12, 1, 0)[0]);
    for (std::uint32_t k{0}; k < 512; ++k) {
        tokens.back().push_back(Token{k * 7 % AC_NUM_CONTEXTS, k % 5});
    }
    check_streams(tokens, false);
}

TEST(TokenCoding, SingleSymbolClustersUsePrefixCodes) {
    std::vector<std::vector<Token>> tokens(5);
    for (std::size_t i{0}; i < tokens.size(); ++i) {
        for (std::uint32_t k{0}; k < 700; ++k) {
            const std::uint32_t context{(k * 37 + static_cast<std::uint32_t>(i)) % AC_NUM_CONTEXTS};
            tokens[i].push_back(Token{context, test_cluster(context) % 4});
        }
    }
    check_streams(tokens, true);
}

TEST(TokenCoding, FewTokensUsePrefixCodes) {
    check_streams(random_tokens(3, 4, 20), true);
}

}  // namespace
}  // namespace cujpegxl
