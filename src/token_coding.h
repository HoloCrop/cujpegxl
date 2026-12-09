// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_SRC_TOKEN_CODING_H_
#define CUJPEGXL_SRC_TOKEN_CODING_H_

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>

#include "src/bitstream/token_stream.h"

namespace cujpegxl {

// A TokenCode's tables on the device: `ans` and `reverse_map` for rANS, `prefix`
// for prefix codes, as signalled by `use_prefix_code`. `reverse_map` holds
// `num_clusters` maps of ANS_TAB_SIZE slots.
struct DeviceTokenCode {
    bool use_prefix_code{false};
    const bitstream::AnsEntryCode* ans{nullptr};
    const std::uint16_t* reverse_map{nullptr};
    const bitstream::PrefixEntryCode* prefix{nullptr};
    std::uint32_t num_clusters{0};
};

// A coded stream on the device: as bitstream::CodedStream, its `num_words`
// words end at its slot's end. `position` is its first byte's offset in the
// placed streams.
struct DeviceCodedStream {
    std::uint64_t head{0};
    std::uint32_t head_bits{0};
    std::uint32_t num_words{0};
    std::uint64_t position{0};
};

// The token streams of a frame's AC groups on the device, as ac_pack_tokens
// leaves them: stream i's entries from `entries + offsets[i]` to
// `entries + offsets[i + 1]`, its raw bits from `raw + raw_offsets[i]`
// (`raw_bits[i]` of them, the word after the last readable), where `layout`
// holds the offsets, raw word offsets and raw bit counts one after another.
struct DeviceTokenStreams {
    const std::uint16_t* entries{nullptr};
    const std::uint64_t* raw{nullptr};
    const std::uint32_t* layout{nullptr};
    std::uint32_t num_streams{0};
};

// Codes every stream as bitstream::code_token_streams does, one thread per
// stream, backwards into the word slot ending at `slot_words + slot_end[i]`
// (coded_stream_capacity_words of the stream), then places the streams one
// after another from `out`, each zero-padded to a whole byte, and their byte
// sizes at `sizes`. Enqueued on `stream`; false on a CUDA error.
bool code_token_streams_device(const DeviceTokenCode& code, const DeviceTokenStreams& streams,
                               const std::size_t* slot_end, std::uint64_t* slot_words,
                               DeviceCodedStream* coded, std::uint32_t* sizes, std::uint8_t* out,
                               cudaStream_t stream);

}  // namespace cujpegxl

#endif  // CUJPEGXL_SRC_TOKEN_CODING_H_
