// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

// Validates the device AC coefficient orders and context clustering against
// their host references, and checks that repeated runs of the token coder are
// identical.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "ac_clustering_reference.h"
#include "coeff_order.h"
#include "coeff_order_reference.h"
#include "entropy.h"
#include "entropy_roundtrip.h"

namespace cujpegxl {
namespace {

void expect_same_orders(const CoeffOrders& got, const CoeffOrders& expected) {
    EXPECT_EQ(std::vector<std::uint16_t>(std::begin(got.order), std::end(got.order)),
              std::vector<std::uint16_t>(std::begin(expected.order), std::end(expected.order)));
    EXPECT_EQ(std::vector<std::uint16_t>(std::begin(got.lehmer), std::end(got.lehmer)),
              std::vector<std::uint16_t>(std::begin(expected.lehmer), std::end(expected.lehmer)));
}

bool natural_orders(const CoeffOrders& orders) {
    return std::all_of(std::begin(orders.lehmer), std::end(orders.lehmer),
                       [](std::uint16_t v) { return v == 0; });
}

void expect_same_clustering(const AcClustering& got, const AcClustering& expected) {
    ASSERT_EQ(got.num_clusters, expected.num_clusters);
    EXPECT_EQ(
        std::vector<std::uint32_t>(std::begin(got.histograms), std::end(got.histograms)),
        std::vector<std::uint32_t>(std::begin(expected.histograms), std::end(expected.histograms)));
    EXPECT_EQ(std::vector<std::uint8_t>(std::begin(got.context_map), std::end(got.context_map)),
              std::vector<std::uint8_t>(std::begin(expected.context_map),
                                        std::end(expected.context_map)));
}

// All-DCT8 quantized AC coefficients of a `w` x `h` frame in the device layout
// (plane-major over channels X, Y, B; blocks in raster order; 64 coefficients
// each), with a deterministic pattern spanning small and large magnitudes so
// the hybrid-uint split (raw trailing bits) and multi-bit prefix codes are
// exercised across groups.
std::vector<std::int32_t> dct8_ac_pattern(std::size_t w, std::size_t h) {
    const std::size_t bw{w / 8};
    const std::size_t bh{h / 8};
    std::vector<std::int32_t> q(3 * bw * bh * 64, 0);
    for (int c{0}; c < 3; ++c) {
        std::int32_t* const plane{&q[static_cast<std::size_t>(c) * bw * bh * 64]};
        for (std::size_t by{0}; by < bh; ++by) {
            for (std::size_t bx{0}; bx < bw; ++bx) {
                std::int32_t* const blk{&plane[(by * bw + bx) * 64]};
                blk[1] = static_cast<std::int32_t>((bx + c) % 7) - 3;
                blk[8] = static_cast<std::int32_t>((by * 2 + c) % 11) - 5;
                blk[9] = static_cast<std::int32_t>((bx + by) % 5) - 2;
                blk[16] = static_cast<std::int32_t>((bx * 3 + by) % 260) - 130;
                blk[2] = static_cast<std::int32_t>((by + c) % 3) - 1;
            }
        }
    }
    return q;
}

// The bytes of the AC groups are checked end to end, decoded by libjxl, in
// frame_encoder_gpu_test and cujpegxl_encode_gpu_test; this pins the token
// coder's own repeatability over a multi-group, multi-batch frame.
TEST(EntropyGpu, Deterministic) {
    constexpr std::size_t w{512};
    constexpr std::size_t h{384};
    const std::vector<std::int32_t> q{dct8_ac_pattern(w, h)};
    const std::vector<std::int8_t> acs((w / 8) * (h / 8), 8);
    AcDeviceTokens a{};
    AcDeviceTokens b{};
    ASSERT_TRUE(ac_tokens_device(q, acs, w, h, 2, a));
    ASSERT_TRUE(ac_tokens_device(q, acs, w, h, 2, b));
    EXPECT_FALSE(natural_orders(a.orders));
    EXPECT_FALSE(a.entries.empty());
    expect_same_orders(a.orders, b.orders);
    EXPECT_EQ(a.context_histograms, b.context_histograms);
    expect_same_clustering(a.clustering, b.clustering);
    EXPECT_EQ(a.layout, b.layout);
    EXPECT_EQ(a.entries, b.entries);
    EXPECT_EQ(a.raw, b.raw);
}

// Statistics with `blocks` first-blocks per side, each position non-zero in a
// random share of them, few distinct shares so that many keys tie.
CoeffOrderStats random_order_stats(std::uint32_t seed, std::uint32_t blocks, std::uint32_t shares) {
    std::mt19937 rng{seed};
    CoeffOrderStats stats{};
    for (std::uint32_t& b : stats.blocks) {
        b = blocks;
    }
    for (std::uint32_t& n : stats.nonzeros) {
        n = static_cast<std::uint32_t>(rng() % shares) * blocks / (shares - 1);
    }
    return stats;
}

void check_orders_match_reference(const CoeffOrderStats& stats) {
    CoeffOrders dev{};
    ASSERT_TRUE(ac_coeff_orders_device(stats, dev));
    expect_same_orders(dev, coeff_orders_reference(stats));
}

TEST(EntropyGpu, CoeffOrdersMatchReference) {
    check_orders_match_reference(random_order_stats(1, 1000, 3));
    check_orders_match_reference(random_order_stats(2, 129600, 50));
    check_orders_match_reference(random_order_stats(3, 7, 8));
}

TEST(EntropyGpu, CoeffOrdersWithoutStatisticsAreNatural) {
    CoeffOrders dev{};
    ASSERT_TRUE(ac_coeff_orders_device(CoeffOrderStats{}, dev));
    EXPECT_TRUE(natural_orders(dev));
    for (int side : {8, 16, 32}) {
        const std::vector<std::uint32_t> natural{
            natural_coeff_order(static_cast<std::size_t>(side))};
        for (int c{0}; c < 3; ++c) {
            const std::uint16_t* const order{dev.order + coeff_order_offset(side, c)};
            EXPECT_EQ(std::vector<std::uint32_t>(order, order + side * side), natural)
                << "side " << side << " channel " << c;
        }
    }
}

TEST(EntropyGpu, CoeffOrderPutsDenserPositionsFirst) {
    CoeffOrderStats stats{};
    stats.blocks[coeff_order_side_index(8)] = 100;
    const std::vector<std::uint32_t> natural{natural_coeff_order(8)};
    // The last natural position, non-zero in every block, moves right after the
    // DC; the others keep their natural order.
    stats.nonzeros[coeff_order_offset(8, 1) + natural[63]] = 100;
    CoeffOrders dev{};
    ASSERT_TRUE(ac_coeff_orders_device(stats, dev));
    const std::uint16_t* const order{dev.order + coeff_order_offset(8, 1)};
    EXPECT_EQ(order[0], natural[0]);
    EXPECT_EQ(order[1], natural[63]);
    for (std::size_t k{2}; k < 64; ++k) {
        EXPECT_EQ(order[k], natural[k - 1]) << k;
    }
    const std::uint16_t* const lehmer{dev.lehmer + coeff_order_offset(8, 1)};
    EXPECT_EQ(lehmer[1], 62);
    expect_same_orders(dev, coeff_orders_reference(stats));
}

// Per-context histograms with `num_contexts` contexts holding tokens, each drawn
// from one of `families` distributions, so that the clustering has structure.
std::vector<std::uint32_t> random_context_histograms(std::uint32_t seed, std::size_t num_contexts,
                                                     std::size_t families) {
    std::mt19937 rng{seed};
    std::vector<std::vector<double>> weights(families, std::vector<double>(AC_CONTEXT_ALPHABET));
    for (std::vector<double>& w : weights) {
        const double decay{0.2 + 0.7 * static_cast<double>(rng() % 1000) / 1000.0};
        double p{1.0};
        for (double& x : w) {
            x = rng() % 7 == 0 ? 0.0 : p;
            p *= decay;
        }
    }
    std::vector<std::uint32_t> hist(AC_NUM_CONTEXTS * AC_CONTEXT_ALPHABET, 0);
    for (std::size_t i{0}; i < num_contexts; ++i) {
        const std::size_t context{rng() % AC_NUM_CONTEXTS};
        const std::vector<double>& w{weights[rng() % families]};
        std::discrete_distribution<std::size_t> symbol{w.begin(), w.end()};
        const std::uint32_t tokens{1 + static_cast<std::uint32_t>(rng() % 5000)};
        for (std::uint32_t t{0}; t < tokens; ++t) {
            ++hist[context * AC_CONTEXT_ALPHABET + symbol(rng)];
        }
    }
    return hist;
}

void check_clustering_matches_reference(const std::vector<std::uint32_t>& hist) {
    AcClustering dev{};
    ASSERT_TRUE(ac_cluster_contexts_device(hist, dev));
    expect_same_clustering(dev, cluster_ac_contexts_reference(hist.data()));
}

TEST(EntropyGpu, ClusteringMatchesReference) {
    check_clustering_matches_reference(random_context_histograms(1, 1500, 48));
    check_clustering_matches_reference(random_context_histograms(2, 300, 5));
    check_clustering_matches_reference(random_context_histograms(3, 7425, 64));
}

TEST(EntropyGpu, ContextMovesToTheClusterCodingItBest) {
    // `moving` starts in `kept`'s initial cluster, but its symbols are those of
    // `target`, alone in another initial cluster.
    // Block contexts 0 and 2: the initial map splits odd from even ones.
    constexpr std::size_t kept{0};
    constexpr std::size_t moving{2};
    constexpr std::size_t target{4 * AC_NUM_BLOCK_CTX};
    ASSERT_EQ(ac_initial_cluster(kept), ac_initial_cluster(moving));
    ASSERT_NE(ac_initial_cluster(kept), ac_initial_cluster(target));
    std::vector<std::uint32_t> hist(AC_NUM_CONTEXTS * AC_CONTEXT_ALPHABET, 0);
    hist[kept * AC_CONTEXT_ALPHABET] = 500;
    hist[kept * AC_CONTEXT_ALPHABET + 1] = 500;
    hist[moving * AC_CONTEXT_ALPHABET + 5] = 100;
    hist[moving * AC_CONTEXT_ALPHABET + 6] = 300;
    hist[target * AC_CONTEXT_ALPHABET + 5] = 1000;
    hist[target * AC_CONTEXT_ALPHABET + 6] = 3000;
    AcClustering dev{};
    ASSERT_TRUE(ac_cluster_contexts_device(hist, dev));
    EXPECT_EQ(dev.num_clusters, 2u);
    EXPECT_EQ(dev.context_map[kept], 0u);
    EXPECT_EQ(dev.context_map[moving], 1u);
    EXPECT_EQ(dev.context_map[target], 1u);
    EXPECT_EQ(dev.histograms[AC_CONTEXT_ALPHABET + 5], 1100u);
    EXPECT_EQ(dev.histograms[AC_CONTEXT_ALPHABET + 6], 3300u);
    expect_same_clustering(dev, cluster_ac_contexts_reference(hist.data()));
}

TEST(EntropyGpu, RefillSeparatesContextsOfOneInitialCluster) {
    // Alone in one initial cluster with disjoint symbols: the Lloyd assignments
    // keep them together, the refill moves one to an empty cluster.
    constexpr std::size_t first{0};
    constexpr std::size_t second{2};
    ASSERT_EQ(ac_initial_cluster(first), ac_initial_cluster(second));
    std::vector<std::uint32_t> hist(AC_NUM_CONTEXTS * AC_CONTEXT_ALPHABET, 0);
    hist[first * AC_CONTEXT_ALPHABET] = 500;
    hist[first * AC_CONTEXT_ALPHABET + 1] = 500;
    hist[second * AC_CONTEXT_ALPHABET + 5] = 100;
    hist[second * AC_CONTEXT_ALPHABET + 6] = 300;
    AcClustering dev{};
    ASSERT_TRUE(ac_cluster_contexts_device(hist, dev));
    EXPECT_EQ(dev.num_clusters, 2u);
    EXPECT_EQ(dev.context_map[first], 0u);
    EXPECT_EQ(dev.context_map[second], 1u);
    expect_same_clustering(dev, cluster_ac_contexts_reference(hist.data()));
}

TEST(EntropyGpu, IdenticalContextsShareOneCluster) {
    std::vector<std::uint32_t> hist(AC_NUM_CONTEXTS * AC_CONTEXT_ALPHABET, 0);
    for (std::size_t context : {5, 900, 7424}) {
        hist[context * AC_CONTEXT_ALPHABET] = 300;
        hist[context * AC_CONTEXT_ALPHABET + 3] = 100;
    }
    AcClustering dev{};
    ASSERT_TRUE(ac_cluster_contexts_device(hist, dev));
    EXPECT_EQ(dev.num_clusters, 1u);
    EXPECT_EQ(dev.histograms[0], 900u);
    EXPECT_EQ(dev.histograms[3], 300u);
    expect_same_clustering(dev, cluster_ac_contexts_reference(hist.data()));
}

TEST(EntropyGpu, EmptyHistogramsGiveOneCluster) {
    const std::vector<std::uint32_t> hist(AC_NUM_CONTEXTS * AC_CONTEXT_ALPHABET, 0);
    AcClustering dev{};
    ASSERT_TRUE(ac_cluster_contexts_device(hist, dev));
    EXPECT_EQ(dev.num_clusters, 1u);
    expect_same_clustering(dev, cluster_ac_contexts_reference(hist.data()));
}

}  // namespace
}  // namespace cujpegxl
