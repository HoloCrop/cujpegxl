// SPDX-License-Identifier: BSD-3-Clause

#include "token_coding.h"

#include <type_traits>

#include "src/bitstream/ans.h"

namespace cujpegxl {
namespace {

using bitstream::ANS_INITIAL_STATE;
using bitstream::ANS_LOG_TAB_SIZE;
using bitstream::ANS_TAB_SIZE;
using bitstream::AnsEntryCode;
using bitstream::PrefixEntryCode;

// 64-bit reciprocal precision of libjxl's PutSymbol (state bits + table bits).
constexpr std::uint32_t RECIPROCAL_PRECISION{32 + ANS_LOG_TAB_SIZE};

// Builds a stream from its end, as bitstream's BackWriter does, a whole word at
// a time: prepend() puts bits before all bits written so far. The earliest
// `fill` bits wait in `acc`; complete words are stored downwards from the slot end.
struct WordWriter {
    std::uint64_t* out;
    std::uint64_t acc{0};
    std::uint32_t fill{0};

    __device__ void prepend(std::uint64_t bits, std::uint32_t n) {
        const std::uint32_t total{fill + n};
        const unsigned __int128 joined{(static_cast<unsigned __int128>(acc) << n) | bits};
        if (total >= 64) {
            *--out = static_cast<std::uint64_t>(joined >> (total - 64));
            fill = total - 64;
            acc = static_cast<std::uint64_t>(joined) & ((std::uint64_t{1} << fill) - 1);
        } else {
            fill = total;
            acc = static_cast<std::uint64_t>(joined);
        }
    }
};

// `n` (at most 32) raw bits from bit `position`, LSB-first.
__device__ std::uint32_t read_raw(const std::uint64_t* raw, std::uint64_t position,
                                  std::uint32_t n) {
    const std::uint64_t word{position / 64};
    const std::uint32_t shift{static_cast<std::uint32_t>(position % 64)};
    std::uint64_t window{raw[word] >> shift};
    if (shift + n > 64) {
        window |= raw[word + 1] << (64 - shift);
    }
    return static_cast<std::uint32_t>(window & ((std::uint64_t{1} << n) - 1));
}

// Tokens one warp codes at a time: eight a lane.
constexpr std::uint32_t TOKENS_PER_LANE{8};
constexpr std::uint32_t CHUNK{32 * TOKENS_PER_LANE};
constexpr std::uint32_t WARPS_PER_BLOCK{4};
// A token's bits: at most 32 raw bits and a 16-bit renormalization or a prefix code of up to 15
// bits.
constexpr std::uint32_t MAX_TOKEN_BITS{48};
// A chunk's bits behind the writer's pending bits.
constexpr std::uint32_t CHUNK_WORDS{(63 + CHUNK * MAX_TOKEN_BITS + 63) / 64};

struct WarpScratch {
    AnsEntryCode code[CHUNK];
    // A token's rANS renormalization: 0x10000 and the state's low 16 bits when it moves them out.
    std::uint32_t renormalization[CHUNK];
    std::uint64_t words[CHUNK_WORDS];
};

__device__ AnsEntryCode entry_code(const DeviceTokenCode& code, std::uint16_t entry,
                                   AnsEntryCode*) {
    return code.ans[entry];
}

__device__ PrefixEntryCode entry_code(const DeviceTokenCode& code, std::uint16_t entry,
                                      PrefixEntryCode*) {
    return code.prefix[entry];
}

__device__ std::uint32_t warp_exclusive_sum(std::uint32_t value, std::uint32_t lane,
                                            std::uint32_t& total) {
    std::uint32_t sum{value};
    for (std::uint32_t offset{1}; offset < 32; offset *= 2) {
        const std::uint32_t other{__shfl_up_sync(0xffffffffu, sum, offset)};
        sum += lane >= offset ? other : 0;
    }
    total = __shfl_sync(0xffffffffu, sum, 31);
    return sum - value;
}

// ORs the `n` (below 64) low bits of `value` into `words` from bit `position`.
__device__ void or_bits(std::uint64_t* words, std::uint32_t position, std::uint64_t value,
                        std::uint32_t n) {
    if (n == 0) {
        return;
    }
    const std::uint32_t shift{position % 64};
    atomicOr(reinterpret_cast<unsigned long long*>(words + position / 64), value << shift);
    if (shift + n > 64) {
        atomicOr(reinterpret_cast<unsigned long long*>(words + position / 64 + 1),
                 value >> (64 - shift));
    }
}

// A cluster's reverse map is a few dozen runs of consecutive table slots, one or two for each
// alias bucket. Each block keeps every cluster's map in shared memory, where lane 0's lookups wait
// a fraction as long as in L2, as a word for each window of RUN_WINDOW slots: the difference from
// a slot to its table slot in the run the window begins in, and if one more run begins in the
// window, where (WINDOW_SPLIT_SHIFT up; NO_SPLIT if none) and its difference. A window of more runs
// is LISTED: its word indexes a copy of the window's differences, one for each slot. Differences
// are stored plus DIFFERENCE_BIAS, which the lookup takes off as it adds.
constexpr std::uint32_t RUN_WINDOW{32};
constexpr std::uint32_t WINDOWS_PER_CLUSTER{ANS_TAB_SIZE / RUN_WINDOW};
constexpr std::uint32_t RUN_MAX_CLUSTERS{64};
// Camera frames have some 300 windows of more than two runs. A block falls back to the reverse map
// in L2 if its frame has more than this.
constexpr std::uint32_t LISTED_CAPACITY{384};
constexpr std::uint32_t DIFFERENCE_BITS{13};
constexpr std::uint32_t DIFFERENCE_MASK{(1u << DIFFERENCE_BITS) - 1};
constexpr std::uint32_t DIFFERENCE_BIAS{ANS_TAB_SIZE};
constexpr std::uint32_t WINDOW_SPLIT_SHIFT{2 * DIFFERENCE_BITS};
constexpr std::uint32_t NO_SPLIT{RUN_WINDOW};
constexpr std::uint32_t LISTED{63};
static_assert(WINDOWS_PER_CLUSTER == 32 * WARPS_PER_BLOCK, "a thread maps a window");
static_assert(2 * ANS_TAB_SIZE <= 1u << DIFFERENCE_BITS && LISTED < 1u << (32 - WINDOW_SPLIT_SHIFT) &&
                  NO_SPLIT < LISTED && LISTED_CAPACITY < 1u << WINDOW_SPLIT_SHIFT,
              "a window's word");

// The block's threads map the clusters' windows, one each, and copy out the differences of
// windows of more than two runs. False if there are more of those than LISTED_CAPACITY.
__device__ bool build_windows(const DeviceTokenCode& code, std::uint32_t* windows,
                              std::uint16_t* listed) {
    __shared__ std::uint32_t warp_totals[WARPS_PER_BLOCK];
    const std::uint32_t warp{threadIdx.x / 32};
    const std::uint32_t lane{threadIdx.x % 32};
    const std::uint32_t first{threadIdx.x * RUN_WINDOW};
    std::uint32_t used{0};
    for (std::uint32_t c{0}; c < code.num_clusters; ++c) {
        const std::uint16_t* const map{code.reverse_map + c * ANS_TAB_SIZE + first};
        std::uint16_t slots[RUN_WINDOW];
#pragma unroll
        for (std::uint32_t k{0}; k < RUN_WINDOW; ++k) {
            slots[k] = __ldg(map + k);
        }
        // The runs that begin after the window's first slot
        std::uint32_t starts{0};
#pragma unroll
        for (std::uint32_t k{1}; k < RUN_WINDOW; ++k) {
            starts |= slots[k] != slots[k - 1] + 1 ? 1u << k : 0u;
        }
        const auto difference{[&](std::uint32_t k) {
            return static_cast<std::uint32_t>(slots[k]) + DIFFERENCE_BIAS - (first + k);
        }};
        const bool is_listed{__popc(starts) > 1};
        std::uint32_t warp_total;
        const std::uint32_t in_warp{warp_exclusive_sum(is_listed ? 1u : 0u, lane, warp_total)};
        if (lane == 0) {
            warp_totals[warp] = warp_total;
        }
        __syncthreads();
        std::uint32_t at{used + in_warp};
        std::uint32_t total{0};
        for (std::uint32_t w{0}; w < WARPS_PER_BLOCK; ++w) {
            at += w < warp ? warp_totals[w] : 0;
            total += warp_totals[w];
        }
        __syncthreads();
        if (used + total > LISTED_CAPACITY) {
            return false;
        }
        std::uint32_t& window{windows[c * WINDOWS_PER_CLUSTER + threadIdx.x]};
        if (is_listed) {
            window = (LISTED << WINDOW_SPLIT_SHIFT) | at;
#pragma unroll
            for (std::uint32_t k{0}; k < RUN_WINDOW; ++k) {
                listed[at * RUN_WINDOW + k] = static_cast<std::uint16_t>(difference(k));
            }
        } else {
            const std::uint32_t split{starts != 0 ? static_cast<std::uint32_t>(__ffs(starts)) - 1
                                                  : NO_SPLIT};
            window = (split << WINDOW_SPLIT_SHIFT) |
                     (difference(split % RUN_WINDOW) << DIFFERENCE_BITS) | difference(0);
        }
        used += total;
    }
    __syncthreads();
    return true;
}

// `a` if `take_a`, else `b`, in PTX: the compiler would otherwise turn a choice between products
// of a common factor into a product of the choice, one step longer for the rANS chain.
__device__ __forceinline__ std::uint32_t select(bool take_a, std::uint32_t a, std::uint32_t b) {
    std::uint32_t chosen;
    asm("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %3, 0;\n\tselp.b32 %0, %1, %2, p;\n\t}"
        : "=r"(chosen)
        : "r"(a), "r"(b), "r"(static_cast<std::uint32_t>(take_a)));
    return chosen;
}

// The table slot of `slot` (a cluster's first slot and the symbol's). Each step on the way from
// the window's word to the result waits on the one before, so there are few of them: a slot
// at `k` in its window is in the second run if the word is below the split k + 1 would make.
__device__ __forceinline__ std::uint32_t window_slot(const std::uint32_t* windows,
                                                     const std::uint16_t* listed,
                                                     std::uint32_t slot) {
    const std::uint32_t window{windows[slot / RUN_WINDOW]};
    const std::uint32_t k{slot % RUN_WINDOW};
    const bool second{window < (k + 1) << WINDOW_SPLIT_SHIFT};
    std::uint32_t difference{second ? (window >> DIFFERENCE_BITS) & DIFFERENCE_MASK
                                    : window & DIFFERENCE_MASK};
    if (window >= LISTED << WINDOW_SPLIT_SHIFT) {
        difference = listed[(window & ((1u << WINDOW_SPLIT_SHIFT) - 1)) * RUN_WINDOW + k];
    }
    return slot % ANS_TAB_SIZE + difference - DIFFERENCE_BIAS;
}

// The shared memory of the clusters' windows and listed differences.
std::size_t window_bytes(std::uint32_t num_clusters) {
    return std::size_t{num_clusters} * WINDOWS_PER_CLUSTER * sizeof(std::uint32_t) +
           std::size_t{LISTED_CAPACITY} * RUN_WINDOW * sizeof(std::uint16_t);
}

// One warp per stream, a chunk of tokens at a time from the stream's end. The
// lanes read their tokens' codes and raw bits; for rANS, lane 0 alone then runs
// the state through the chunk, as each step's table lookup waits on the last.
// Each token's bits then follow from its code, raw bits and renormalization:
// the lanes place them all at once behind the bits pending from later chunks,
// and store the whole words from the top, as WordWriter would one at a time.
template <typename Code>
__global__ void code_streams_kernel(DeviceTokenCode code, DeviceTokenStreams streams,
                                    const std::size_t* slot_end, std::uint64_t* slot_words,
                                    DeviceCodedStream* coded, bool use_windows) {
    // Raw storage: the entry codes' member initializers rule out a __shared__ array of them.
    __shared__ alignas(WarpScratch) unsigned char storage[WARPS_PER_BLOCK * sizeof(WarpScratch)];
    // The windows, then the listed windows' differences, as window_bytes() sizes them
    extern __shared__ uint4 run_storage[];
    auto* const scratch_by_warp{reinterpret_cast<WarpScratch*>(storage)};
    const std::uint32_t warp{threadIdx.x / 32};
    const std::uint32_t lane{threadIdx.x % 32};
    const std::uint32_t i{blockIdx.x * WARPS_PER_BLOCK + warp};
    constexpr bool ANS{std::is_same_v<Code, AnsEntryCode>};
    auto* const windows{reinterpret_cast<std::uint32_t*>(run_storage)};
    auto* const listed{reinterpret_cast<std::uint16_t*>(windows + code.num_clusters * WINDOWS_PER_CLUSTER)};
    bool have_windows{false};
    if constexpr (ANS) {
        // Every thread of the block, before those without a stream leave
        have_windows = use_windows && build_windows(code, windows, listed);
    }
    if (i >= streams.num_streams) {
        return;
    }
    WarpScratch& scratch{scratch_by_warp[warp]};
    const std::uint32_t* offsets{streams.layout};
    const std::uint32_t* raw_offsets{offsets + streams.num_streams + 1};
    const std::uint32_t* raw_bit_counts{raw_offsets + streams.num_streams + 1};
    const std::uint16_t* const entries{streams.entries + offsets[i]};
    const std::uint64_t* const raw{streams.raw + raw_offsets[i]};
    std::uint32_t left{offsets[i + 1] - offsets[i]};
    std::uint64_t raw_end{raw_bit_counts[i]};
    std::uint64_t* const end{slot_words + slot_end[i]};
    // The writer, the same in every lane
    WordWriter writer{end};
    std::uint32_t state{ANS_INITIAL_STATE};
    while (left != 0) {
        const std::uint32_t count{min(left, CHUNK)};
        const std::uint32_t base{left - count};
        Code codes[TOKENS_PER_LANE];
        std::uint32_t raw_values[TOKENS_PER_LANE];
        std::uint32_t lane_raw_bits{0};
#pragma unroll
        for (std::uint32_t k{0}; k < TOKENS_PER_LANE; ++k) {
            const std::uint32_t j{lane * TOKENS_PER_LANE + k};
            codes[k] = j < count ? entry_code(code, entries[base + j], static_cast<Code*>(nullptr))
                                 : Code{};
            lane_raw_bits += codes[k].raw_bits;
        }
        // The chunk's raw bits end where the previous chunk's began.
        std::uint32_t chunk_raw_bits;
        std::uint64_t position{raw_end + warp_exclusive_sum(lane_raw_bits, lane, chunk_raw_bits)};
        position -= chunk_raw_bits;
#pragma unroll
        for (std::uint32_t k{0}; k < TOKENS_PER_LANE; ++k) {
            raw_values[k] = codes[k].raw_bits != 0 ? read_raw(raw, position, codes[k].raw_bits) : 0;
            position += codes[k].raw_bits;
        }
        if constexpr (ANS) {
#pragma unroll
            for (std::uint32_t k{0}; k < TOKENS_PER_LANE; ++k) {
                scratch.code[lane * TOKENS_PER_LANE + k] = codes[k];
            }
            __syncwarp();
            // The chain, a copy for each way of looking up a slot, outside its loop
            const auto run_chain{[&](auto table_slot) {
                AnsEntryCode next{scratch.code[count - 1]};
                for (std::uint32_t j{count}; j-- > 0;) {
                    const AnsEntryCode c{next};
                    if (j != 0) {
                        next = scratch.code[j - 1];
                    }
                    // The state is renormalized if its top table bits reach the frequency: if
                    // above this, which for a frequency of ANS_TAB_SIZE it never is.
                    const std::uint32_t threshold{
                        (std::uint32_t{c.freq} << (32 - ANS_LOG_TAB_SIZE)) - 1};
                    const bool renormalize{state > threshold};
                    scratch.renormalization[j] = renormalize ? 0x10000u | (state & 0xffffu) : 0u;
                    // Both quotients at once, as the comparison is made, rather than after it
                    const std::uint32_t low{state >> 16};
                    const auto quotient{[&](std::uint32_t x) {
                        return static_cast<std::uint32_t>((x * c.reciprocal) >> RECIPROCAL_PRECISION);
                    }};
                    const std::uint32_t v_state{quotient(state)};
                    const std::uint32_t v_low{quotient(low)};
                    const std::uint32_t v{select(renormalize, v_low, v_state)};
                    // Negated beforehand, rather than v after
                    const std::uint32_t minus_freq{0u - c.freq};
                    const std::uint32_t slot{select(renormalize, low, state) + c.slot + v * minus_freq};
                    state = (v << ANS_LOG_TAB_SIZE) + table_slot(slot);
                }
            }};
            if (lane == 0) {
                if (have_windows) {
                    run_chain([&](std::uint32_t slot) { return window_slot(windows, listed, slot); });
                } else {
                    run_chain([&](std::uint32_t slot) {
                        return static_cast<std::uint32_t>(__ldg(code.reverse_map + slot));
                    });
                }
            }
            __syncwarp();
        }
        // Token j's bits sit above those of the tokens before it, the chunk's
        // above the pending bits' place: `writer.acc` goes above them all.
        std::uint64_t values[TOKENS_PER_LANE];
        std::uint32_t lengths[TOKENS_PER_LANE];
        std::uint32_t lane_bits{0};
#pragma unroll
        for (std::uint32_t k{0}; k < TOKENS_PER_LANE; ++k) {
            if constexpr (ANS) {
                const std::uint32_t j{lane * TOKENS_PER_LANE + k};
                const std::uint32_t r{j < count ? scratch.renormalization[j] : 0u};
                const std::uint32_t shift{r != 0 ? 16u : 0u};
                values[k] = (std::uint64_t{raw_values[k]} << shift) | (r & 0xffffu);
                lengths[k] = codes[k].raw_bits + shift;
            } else {
                values[k] = (std::uint64_t{raw_values[k]} << codes[k].depth) | codes[k].bits;
                lengths[k] = codes[k].raw_bits + codes[k].depth;
            }
            lane_bits += lengths[k];
        }
        std::uint32_t chunk_bits;
        std::uint32_t at{warp_exclusive_sum(lane_bits, lane, chunk_bits)};
        const std::uint32_t total{chunk_bits + writer.fill};
        for (std::uint32_t w{lane}; w < (total + 63) / 64; w += 32) {
            scratch.words[w] = 0;
        }
        __syncwarp();
#pragma unroll
        for (std::uint32_t k{0}; k < TOKENS_PER_LANE; ++k) {
            or_bits(scratch.words, at, values[k], lengths[k]);
            at += lengths[k];
        }
        if (lane == 0) {
            or_bits(scratch.words, chunk_bits, writer.acc, writer.fill);
        }
        __syncwarp();
        const std::uint32_t whole{total / 64};
        for (std::uint32_t w{lane}; w < whole; w += 32) {
            const std::uint32_t from{total - 64 * (w + 1)};
            const std::uint32_t shift{from % 64};
            std::uint64_t word{scratch.words[from / 64] >> shift};
            if (shift != 0) {
                word |= scratch.words[from / 64 + 1] << (64 - shift);
            }
            writer.out[-1 - static_cast<std::int64_t>(w)] = word;
        }
        writer.out -= whole;
        writer.fill = total % 64;
        writer.acc =
            writer.fill != 0 ? scratch.words[0] & ((std::uint64_t{1} << writer.fill) - 1) : 0;
        __syncwarp();
        left = base;
        raw_end -= chunk_raw_bits;
    }
    if (lane != 0) {
        return;
    }
    if constexpr (ANS) {
        writer.prepend(state, 32);
    }
    // The leading partial word is the head; with none, the first whole word is.
    DeviceCodedStream result{writer.acc, writer.fill, static_cast<std::uint32_t>(end - writer.out)};
    if (result.head_bits == 0 && result.num_words != 0) {
        result = {*writer.out, 64, result.num_words - 1, 0};
    }
    coded[i] = result;
}

// Serial: a frame has at most a few hundred streams.
__global__ void size_streams_kernel(DeviceCodedStream* coded, std::uint32_t num_streams,
                                    std::uint32_t* sizes) {
    std::uint64_t position{0};
    for (std::uint32_t i{0}; i < num_streams; ++i) {
        DeviceCodedStream& c{coded[i]};
        sizes[i] =
            static_cast<std::uint32_t>((c.head_bits + 64 * std::uint64_t{c.num_words} + 7) / 8);
        c.position = position;
        position += sizes[i];
    }
}

// One block per stream: each thread writes bytes of the stream's head then words.
__global__ void place_streams_kernel(const DeviceCodedStream* coded, const std::size_t* slot_end,
                                     const std::uint64_t* slot_words, const std::uint32_t* sizes,
                                     std::uint8_t* out) {
    const DeviceCodedStream c{coded[blockIdx.x]};
    const std::uint64_t* const words{slot_words + slot_end[blockIdx.x] - c.num_words};
    std::uint8_t* const dst{out + c.position};
    for (std::uint32_t b{threadIdx.x}; b < sizes[blockIdx.x]; b += blockDim.x) {
        const std::uint64_t bit{8 * std::uint64_t{b}};
        std::uint64_t window;
        if (bit < c.head_bits) {
            window = c.head >> bit;
            if (bit + 8 > c.head_bits && c.num_words != 0) {
                window |= words[0] << (c.head_bits - bit);
            }
        } else {
            const std::uint64_t k{bit - c.head_bits};
            const std::uint32_t shift{static_cast<std::uint32_t>(k % 64)};
            window = words[k / 64] >> shift;
            if (shift > 56 && k / 64 + 1 < c.num_words) {
                window |= words[k / 64 + 1] << (64 - shift);
            }
        }
        dst[b] = static_cast<std::uint8_t>(window);
    }
}

}  // namespace

bool code_token_streams_device(const DeviceTokenCode& code, const DeviceTokenStreams& streams,
                               const std::size_t* slot_end, std::uint64_t* slot_words,
                               DeviceCodedStream* coded, std::uint32_t* sizes, std::uint8_t* out,
                               cudaStream_t stream) {
    const std::uint32_t n{streams.num_streams};
    const std::uint32_t blocks{(n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK};
    if (code.use_prefix_code) {
        code_streams_kernel<PrefixEntryCode><<<blocks, 32 * WARPS_PER_BLOCK, 0, stream>>>(
            code, streams, slot_end, slot_words, coded, false);
    } else {
        const bool use_windows{code.num_clusters <= RUN_MAX_CLUSTERS};
        const std::size_t dynamic{use_windows ? window_bytes(code.num_clusters) : 0};
        if (cudaFuncSetAttribute(code_streams_kernel<AnsEntryCode>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(window_bytes(RUN_MAX_CLUSTERS))) != cudaSuccess) {
            return false;
        }
        code_streams_kernel<AnsEntryCode><<<blocks, 32 * WARPS_PER_BLOCK, dynamic, stream>>>(
            code, streams, slot_end, slot_words, coded, use_windows);
    }
    size_streams_kernel<<<1, 1, 0, stream>>>(coded, n, sizes);
    place_streams_kernel<<<n, 256, 0, stream>>>(coded, slot_end, slot_words, sizes, out);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace cujpegxl
