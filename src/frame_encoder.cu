#include <cstdio>
#include <string>
// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#include "frame_encoder.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <numeric>
#include <optional>
#include <thread>
#include <tuple>

#include <cuda_runtime.h>

#include <cuda_fp16.h>

#include "ac_clustering.h"
#include "coeff_order.h"
#include "entropy.h"
#include "frontend_fused.h"
#include "frontend_quantize.h"
#include "prefix_build.h"
#include "quant_calibration.h"
#include "src/bitstream/ans.h"
#include "src/bitstream/container.h"
#include "src/bitstream/frame_assembly.h"
#include "src/bitstream/token_stream.h"
#include "token_coding.h"
#include "vardct_layout.h"
#include "worker_pool.h"

namespace cujpegxl {
namespace {
__global__ void accumulate_order_statistics(unsigned* history, const unsigned* local,
                                            unsigned count) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count)
        history[index] += local[index];
}

__global__ void age_histograms(unsigned* hist, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        hist[i] /= 2;
}

__global__ void finish_groups(const unsigned* layout, unsigned ng, unsigned* sizes,
                              const unsigned char* body, unsigned char* result) {
    unsigned g = blockIdx.y;
    const unsigned* bits = layout + 2 * (ng + 1);
    unsigned count = (bits[g] + 7) / 8, offset = 0;
    for (unsigned i = 0; i < g; ++i)
        offset += (bits[i] + 7) / 8;
    if (threadIdx.x == 0 && blockIdx.x == 0)
        sizes[g] = count;
    body += 8 * layout[ng + 1 + g];
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        result[offset + i] = body[i];
}
using Clock = std::chrono::steady_clock;

constexpr EncodeResult ENCODE_FAILED{EncodeStatus::FAILED, 0};

constexpr std::size_t TEXTURE_PITCH_ALIGNMENT{32};

double us_since(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

std::size_t aligned_plane_pitch(std::size_t width) {
    return (width + 511) & ~std::size_t{511};
}

struct Plane {
    const std::uint8_t* data;
    std::size_t pitch;
};

// `plane` itself if a texture can sample its pitch, else its `row_bytes` x `rows`
// copy into `aligned` at aligned_plane_pitch(width), enqueued on `stream`.
// Nullopt on a CUDA error.
std::optional<Plane> texture_plane(Plane plane, std::size_t row_bytes, std::size_t rows,
                                   std::size_t width, std::uint8_t* aligned, cudaStream_t stream) {
    if (plane.pitch % TEXTURE_PITCH_ALIGNMENT == 0) {
        return plane;
    }
    const Plane copy{aligned, aligned_plane_pitch(width)};
    if (cudaMemcpy2DAsync(aligned, copy.pitch, plane.data, plane.pitch, row_bytes, rows,
                          cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        return std::nullopt;
    }
    return copy;
}

// Grow-only page-locked host buffer of `T`, kept across frames.
template <typename T>
class PinnedBuffer {
public:
    PinnedBuffer() = default;
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    ~PinnedBuffer() {
        if (data_ != nullptr) {
            cudaFreeHost(data_);
        }
    }

    // Makes room for `count` elements; the contents are not kept.
    bool reserve(std::size_t count) {
        if (count <= capacity_) {
            return true;
        }
        if (data_ != nullptr) {
            cudaFreeHost(data_);
            data_ = nullptr;
            capacity_ = 0;
        }
        // Headroom, so that frames of slowly growing size do not reallocate
        // every time.
        const std::size_t grown{count + count / 4};
        void* p{nullptr};
        if (cudaHostAlloc(&p, grown * sizeof(T), cudaHostAllocPortable) != cudaSuccess) {
            return false;
        }
        data_ = static_cast<T*>(p);
        capacity_ = grown;
        return true;
    }

    T* data() const { return data_; }

private:
    T* data_{nullptr};
    std::size_t capacity_{0};
};

// Grow-only device allocation, kept across frames. Persistent scratch keeps the
// frames in flight independent: per-frame stream-ordered allocations would let
// the pool hand a block freed by one frame's stream to another's, ordering the
// two.
class DeviceArena {
public:
    DeviceArena() = default;
    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;
    ~DeviceArena() {
        if (data_ != nullptr) {
            cudaFree(data_);
        }
    }

    // Makes room for `bytes`; the contents are not kept.
    bool reserve(std::size_t bytes) {
        if (bytes <= capacity_) {
            return true;
        }
        if (data_ != nullptr) {
            cudaFree(data_);
            data_ = nullptr;
            capacity_ = 0;
        }
        void* p{nullptr};
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            return false;
        }
        data_ = static_cast<std::uint8_t*>(p);
        capacity_ = bytes;
        return true;
    }

    std::uint8_t* data() const { return data_; }

private:
    std::uint8_t* data_{nullptr};
    std::size_t capacity_{0};
};

// Hands out consecutive aligned ranges from address `base`; with base 0 it only
// measures their total size.
class ArenaCarver {
public:
    explicit ArenaCarver(std::uintptr_t base) : base_{base} {}

    template <typename T>
    T* take(std::size_t count) {
        constexpr std::size_t ALIGNMENT{256};
        offset_ = (offset_ + ALIGNMENT - 1) & ~(ALIGNMENT - 1);
        T* const p{reinterpret_cast<T*>(base_ + offset_)};
        offset_ += count * sizeof(T);
        return p;
    }

    std::size_t size() const { return offset_; }

private:
    std::uintptr_t base_;
    std::size_t offset_{0};
};

struct FrameBuffers {
    std::uint8_t* aligned_luma{nullptr};
    std::uint8_t* aligned_chroma{nullptr};
    unsigned* lengths;
    unsigned char* body;
    __half* coeffs{nullptr};
    std::int8_t* acs{nullptr};
    std::int8_t* ytox_map{nullptr};
    std::int8_t* ytob_map{nullptr};
    float* adaptive_field{nullptr};
    std::uint32_t* field_histogram{nullptr};
    std::int32_t* quant_field{nullptr};
    QuantCalibration* calibration{nullptr};
    CoeffOrderStats* local_order{};
    std::int16_t* ac{nullptr};
    std::int32_t* dc{nullptr};
    std::int32_t* nz_exact{nullptr};
    std::int32_t* nz_grid{nullptr};
    std::uint32_t* context_hist{nullptr};
    std::uint8_t* cluster_scratch{nullptr};
    std::uint64_t* item_sizes{nullptr};
    std::uint32_t* token_records{nullptr};
    std::uint8_t* layout_scratch{nullptr};
    std::uint64_t* chunk_base{nullptr};
    std::uint32_t* layout{nullptr};
    std::uint32_t* ac_counters{nullptr};
    std::uint32_t* dc_group_hist{nullptr};
    std::uint8_t* dc_stats_scratch{nullptr};
    std::size_t* fb_pos{nullptr};
    std::size_t* fbc{nullptr};
    std::uint8_t* dc_depth{nullptr};
    std::uint16_t* dc_bits{nullptr};
    std::uint8_t* am_depth{nullptr};
    std::uint16_t* am_bits{nullptr};
    DcPrefixFragment* dc_fragments;
    std::uint8_t* pre{nullptr};
    std::uint32_t* pre_off{nullptr};
    std::uint32_t* pre_bits{nullptr};
    std::uint8_t* mid{nullptr};
    std::uint32_t* mid_off{nullptr};
    std::uint32_t* mid_bits{nullptr};
    std::uint8_t* dc_body{nullptr};
    std::uint32_t* dc_sizes{nullptr};
    std::uint32_t* dc_offsets{nullptr};
    std::uint8_t* dc_scratch{nullptr};
};

FrameBuffers carve_frame_buffers(ArenaCarver& carver, std::size_t width, std::size_t height) {
    const std::size_t blocks{(width / 8) * (height / 8)};
    const std::size_t color_tiles{(((width / 8) + 7) / 8) * (((height / 8) + 7) / 8)};
    const std::size_t num_ac{bitstream::ac_group_count(width, height)};
    const std::size_t num_dc{bitstream::dc_group_count(width, height)};
    const std::size_t codes{num_dc * bitstream::HISTOGRAM_STRIDE};
    return FrameBuffers{
        .aligned_luma = carver.take<std::uint8_t>(aligned_plane_pitch(width) * height),
        .aligned_chroma = carver.take<std::uint8_t>(aligned_plane_pitch(width) * (height / 2)),
        .lengths = carver.take<unsigned>(num_ac),
        .body = carver.take<unsigned char>(2 * ac_max_tokens(width, height)),
        .coeffs = carver.take<__half>(3 * blocks * COEFFS_PER_BLOCK),
        .acs = carver.take<std::int8_t>(blocks),
        .ytox_map = carver.take<std::int8_t>(color_tiles),
        .ytob_map = carver.take<std::int8_t>(color_tiles),
        .adaptive_field = carver.take<float>(blocks),
        .field_histogram = carver.take<std::uint32_t>(ADAPTIVE_FIELD_BINS),
        .quant_field = carver.take<std::int32_t>(blocks),
        .calibration = carver.take<QuantCalibration>(1),
        .local_order = carver.take<CoeffOrderStats>(1),
        .ac = carver.take<std::int16_t>(3 * blocks * COEFFS_PER_BLOCK),
        .dc = carver.take<std::int32_t>(3 * blocks),
        .nz_exact = carver.take<std::int32_t>(3 * blocks),
        .nz_grid = carver.take<std::int32_t>(3 * blocks),
        .context_hist = carver.take<std::uint32_t>(AC_NUM_CONTEXTS * AC_CONTEXT_ALPHABET),
        .cluster_scratch = carver.take<std::uint8_t>(ac_cluster_scratch_bytes()),
        .item_sizes = carver.take<std::uint64_t>(3 * blocks),
        .token_records = carver.take<std::uint32_t>(ac_max_tokens(width, height)),
        .layout_scratch = carver.take<std::uint8_t>(ac_token_layout_scratch_bytes(width, height)),
        .chunk_base = carver.take<std::uint64_t>(ac_token_chunks(width, height)),
        .layout = carver.take<std::uint32_t>(3 * num_ac + 2),
        .ac_counters = carver.take<std::uint32_t>(ac_counter_words(width, height)),
        .dc_group_hist = carver.take<std::uint32_t>(3 * num_dc * AC_HISTOGRAM_SIZE),
        .dc_stats_scratch = carver.take<std::uint8_t>(dc_group_stats_scratch_bytes(width, height)),
        .fb_pos = carver.take<std::size_t>(num_dc * DC_FIRST_BLOCK_STRIDE),
        .fbc = carver.take<std::size_t>(num_dc),
        .dc_depth = carver.take<std::uint8_t>(2 * codes),
        .dc_bits = carver.take<std::uint16_t>(2 * codes),
        .am_depth = carver.take<std::uint8_t>(codes),
        .am_bits = carver.take<std::uint16_t>(codes),
        .dc_fragments = carver.take<DcPrefixFragment>(2 + 8 * num_dc),
        .pre = carver.take<std::uint8_t>(num_dc * DC_BLOB_STRIDE),
        .pre_off = carver.take<std::uint32_t>(num_dc),
        .pre_bits = carver.take<std::uint32_t>(num_dc),
        .mid = carver.take<std::uint8_t>(num_dc * DC_BLOB_STRIDE),
        .mid_off = carver.take<std::uint32_t>(num_dc),
        .mid_bits = carver.take<std::uint32_t>(num_dc),
        .dc_body = carver.take<std::uint8_t>(section_capacities(width, height).dc_groups),
        .dc_sizes = carver.take<std::uint32_t>(num_dc),
        .dc_offsets = carver.take<std::uint32_t>(num_dc),
        .dc_scratch = carver.take<std::uint8_t>(dc_encode_scratch_bytes(width, height)),
    };
}

// A frame in flight: its parameters and result, and the resources it uses. The
// device work runs on `stream`, with the DC path on `dc_stream`.
struct Slot {
    uint64_t finished{UINT64_MAX};
    Slot() = default;
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;
    ~Slot() {
        textures.reset();
        release();
    }

    // Creates the streams and events on the current device, once.
    bool init();
    void release();
    // Waits until the slot's streams and copies have no queued work. False on a
    // CUDA error.
    bool wait_idle();

    bool ready{false};
    cudaStream_t stream{nullptr};
    cudaStream_t dc_stream{nullptr};
    cudaEvent_t input_ready{nullptr};
    cudaEvent_t forked{nullptr};
    cudaEvent_t layout_copied{nullptr};
    cudaEvent_t dc_sizes_copied{nullptr};
    cudaEvent_t ac_complete{nullptr};
    cudaEvent_t ac_coded{nullptr};
    std::array<cudaEvent_t, 2> stream_idle{};

    DeviceArena arena;
    FrameBuffers device{};
    PinnedBuffer<QuantCalibration> calibration;
    PinnedBuffer<AcClustering> clustering;
    PinnedBuffer<CoeffOrders> coeff_orders;
    PinnedBuffer<unsigned> ac_lengths;
    DeviceArena raw_gpu;
    // The AC streams' code tables, word slots and coded bytes, and their sizes on the host
    DeviceArena coding;
    PinnedBuffer<std::uint8_t> coding_tables;
    PinnedBuffer<std::uint32_t> ac_sizes;
    PinnedBuffer<std::uint32_t> dc_sizes;
    std::optional<Nv12Textures> textures;

    std::size_t width{0};
    std::size_t height{0};
    float field_distance{0};  // A positive distance identifies the resident uniform field.
    std::uint8_t* out_file{nullptr};
    std::size_t out_capacity{0};
    std::vector<StageTiming>* stats{nullptr};
    uint64_t model_generation{UINT64_MAX};
    Clock::time_point entropy_start{};
    EncodeResult result{};
};

bool Slot::init() {
    if (ready) {
        return true;
    }
    release();
    const auto create_event = [](cudaEvent_t& e) {
        return cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
    };
    // Events the host waits on put the waiting thread to sleep instead of spinning.
    const auto create_host_event = [](cudaEvent_t& e) {
        return cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync) ==
               cudaSuccess;
    };
    // The main stream gets a priority above the DC stream's, so that the block
    // scheduler dispatches the AC path's short kernels ahead of pending blocks
    // of the DC path's large grids, and no higher: the caller's own work, such as
    // image processing that must keep up with cameras, can come before both.
    // Non-blocking, so that the slots' streams do not synchronize with each
    // other through the legacy default stream.
    int least_priority{0};
    int greatest_priority{0};
    ready = cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority) == cudaSuccess &&
            cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking,
                                         std::max(greatest_priority, least_priority - 1)) ==
                cudaSuccess &&
            cudaStreamCreateWithPriority(&dc_stream, cudaStreamNonBlocking, least_priority) ==
                cudaSuccess &&
            create_event(input_ready) && create_event(forked) && create_host_event(layout_copied) &&
            create_host_event(dc_sizes_copied) && create_host_event(ac_complete) &&
            create_host_event(ac_coded);
    for (cudaEvent_t& e : stream_idle) {
        ready = ready && create_host_event(e);
    }
    return ready;
}

bool Slot::wait_idle() {
    const std::array<cudaStream_t, 2> streams{stream, dc_stream};
    for (std::size_t i{0}; i < streams.size(); ++i) {
        if (cudaEventRecord(stream_idle[i], streams[i]) != cudaSuccess ||
            cudaEventSynchronize(stream_idle[i]) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

void Slot::release() {
    const auto destroy_event = [](cudaEvent_t& e) {
        if (e != nullptr) {
            cudaEventDestroy(e);
            e = nullptr;
        }
    };
    for (cudaEvent_t* e :
         {&input_ready, &forked, &layout_copied, &dc_sizes_copied, &ac_complete, &ac_coded}) {
        destroy_event(*e);
    }
    for (cudaEvent_t& e : stream_idle) {
        destroy_event(e);
    }
    for (cudaStream_t* s : {&stream, &dc_stream}) {
        if (*s != nullptr) {
            cudaStreamDestroy(*s);
            *s = nullptr;
        }
    }
    ready = false;
}

}  // namespace

SectionCapacities section_capacities(std::size_t width, std::size_t height) {
    const std::size_t blocks{(padded_422_width(width) / 8) * (padded_to_blocks(height) / 8)};
    const std::size_t num_ac{bitstream::ac_group_count(width, height)};
    const std::size_t num_dc{bitstream::dc_group_count(width, height)};
    return SectionCapacities{3 * blocks * 384 + num_ac * 64 + 4096,
                             48 * blocks + 2 * num_dc * DC_BLOB_STRIDE + num_dc * 64 + 4096,
                             std::size_t{1} << 16};
}

std::size_t max_encoded_size(std::size_t width, std::size_t height) {
    // The container framing, codestream headers, FrameHeader and DcGlobal take
    // well under FIXED_HEADERS_BOUND; a TOC entry takes at most 4 bytes.
    constexpr std::size_t FIXED_HEADERS_BOUND{1024};
    constexpr std::size_t TOC_ENTRY_BOUND{4};
    const std::size_t num_sections{bitstream::dc_group_count(width, height) +
                                   bitstream::ac_group_count(width, height) + 2};
    const SectionCapacities caps{section_capacities(width, height)};
    return caps.ac_groups + caps.dc_groups + caps.ac_global + FIXED_HEADERS_BOUND +
           TOC_ENTRY_BOUND * num_sections;
}

// Frames update a shared device model in submission order. Each slot retains
// its model snapshot until the driver has serialized its self-contained file.
struct FrameCodeWriter {
    explicit FrameCodeWriter(size_t count) : workers(count) {}
    WorkerPool workers;
    bitstream::TokenCode code;
    std::vector<std::size_t> slot_end;
    std::vector<uint8_t> dc_global;
    bitstream::QuantParams dc_params{};
    std::vector<uint8_t> ac_global;
    std::vector<uint32_t> section_sizes;
    EncodeResult write(Slot& slot);
};

struct FrameEncoder::State {
    State(int device_ordinal, GpuArch arch, std::size_t worker_threads, std::size_t pipeline_depth)
        : device{device_ordinal},
          arch{arch},
          depth{pipeline_depth},
          slots{std::make_unique<Slot[]>(pipeline_depth)} {
        // A team per frame in flight: each waits on its frame's coding on the device, so frames
        // code together.
        const size_t teams = std::min(pipeline_depth, std::max(size_t{1}, worker_threads));
        for (size_t i = 0; i < teams; i++) {
            const size_t count = worker_threads / teams + (i < worker_threads % teams);
            drivers.emplace_back([this, count] { drive(count); });
        }
    }
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    ~State() {
        {
            const std::lock_guard<std::mutex> lock{mutex};
            stop = true;
        }
        submitted_cv.notify_all();
        for (auto& thread : drivers)
            thread.join();
    }
    bool enqueue_frame(Slot& slot, const std::uint8_t* luma, std::size_t luma_pitch,
                       const std::uint8_t* chroma, std::size_t chroma_pitch,
                       cudaStream_t input_stream, float distance);
    void drive(size_t count);

    const int device;
    const GpuArch arch;
    const std::size_t depth;
    const std::unique_ptr<Slot[]> slots;
    DeviceArena entropy_model;
    DeviceArena order_model;
    std::mutex mutex;
    std::condition_variable submitted_cv;
    std::condition_variable completed_cv;
    std::uint64_t submitted{0};
    std::uint64_t claimed{0};
    std::uint64_t received{0};
    bool stop{false};
    std::vector<std::thread> drivers;
};

bool FrameEncoder::State::enqueue_frame(Slot& slot, const std::uint8_t* luma,
                                        std::size_t luma_pitch, const std::uint8_t* chroma,
                                        std::size_t chroma_pitch, cudaStream_t input_stream,
                                        float distance) {
    // The stages after the front end cover the frame padded to whole blocks.
    const std::size_t width{padded_422_width(slot.width)};
    const std::size_t height{padded_to_blocks(slot.height)};
    const std::size_t num_ac{bitstream::ac_group_count(width, height)};
    const std::size_t num_dc{bitstream::dc_group_count(width, height)};

    ArenaCarver measure{0};
    carve_frame_buffers(measure, width, height);
    if (!slot.arena.reserve(measure.size()) || !slot.ac_lengths.reserve(3 * num_ac + 2) ||
        !slot.calibration.reserve(1) || !slot.clustering.reserve(1) ||
        !slot.coeff_orders.reserve(1) || !slot.dc_sizes.reserve(num_dc)) {
        return false;
    }
    ArenaCarver carver{reinterpret_cast<std::uintptr_t>(slot.arena.data())};
    slot.device = carve_frame_buffers(carver, width, height);
    const FrameBuffers& d{slot.device};

    // Only `slot.stream` reads the image; the other streams fork from it later.
    if (cudaEventRecord(slot.input_ready, input_stream) != cudaSuccess ||
        cudaStreamWaitEvent(slot.stream, slot.input_ready, 0) != cudaSuccess) {
        return false;
    }
    if (!order_model.reserve(sizeof(CoeffOrderStats) + sizeof(CoeffOrders)))
        return false;
    auto* order_history = reinterpret_cast<CoeffOrderStats*>(order_model.data());
    auto* orders = reinterpret_cast<CoeffOrders*>(order_history + 1);
    const auto frontend_start = Clock::now();
    const bool initialize_field = slot.field_distance != distance;
    bool ready;
    if (chroma == nullptr) {
        ready = encode_rgb_frontend(luma, luma_pitch, slot.width, slot.height, distance, d.coeffs,
                                    d.acs, d.adaptive_field, d.field_histogram, d.quant_field,
                                    d.calibration, slot.stream, initialize_field);
    } else {
        const std::optional<Plane> luma_src{texture_plane(
            {luma, luma_pitch}, slot.width, slot.height, width, d.aligned_luma, slot.stream)};
        const std::optional<Plane> chroma_src{
            texture_plane({chroma, chroma_pitch}, (slot.width + 1) / 2 * 2, (slot.height + 1) / 2,
                          width, d.aligned_chroma, slot.stream)};
        if (!luma_src || !chroma_src) {
            return false;
        }
        slot.textures.emplace(luma_src->data, luma_src->pitch, chroma_src->data, chroma_src->pitch,
                              slot.width, slot.height, slot.stream);

        ready = encode_frontend(*slot.textures, slot.width, slot.height, distance, d.coeffs, d.acs,
                                d.adaptive_field, d.field_histogram, d.quant_field, d.calibration,
                                slot.stream, initialize_field);
    }
    if (!ready) {
        return false;
    }
    slot.field_distance = distance;
    if (submitted != 0 &&
        cudaMemsetAsync(d.local_order, 0, sizeof(*d.local_order), slot.stream) != cudaSuccess)
        return false;
    select_pair_precision(d.coeffs, width / 8, height / 8, d.quant_field, d.nz_grid, d.calibration,
                          slot.stream);
    if (!quantize_scan_residual(d.coeffs, d.acs, d.quant_field, d.calibration, width, height,
                                d.ytox_map, d.ytob_map, d.ac, d.dc, d.nz_exact, d.nz_grid,
                                d.local_order, slot.stream,
                                submitted == 0 ? -1 : int(submitted % 16))) {
        return false;
    }
    if (slot.stats != nullptr) {
        // Instrumentation-only wait, so that the front end's wall time is its own.
        if (cudaStreamSynchronize(slot.stream) != cudaSuccess) {
            return false;
        }
        slot.stats->push_back(StageTiming{"frontend", 0, us_since(frontend_start), 0.0});
    }
    slot.entropy_start = Clock::now();

    // The DC path (DcGroup histograms, prefix codes and sections) runs on its own
    // stream alongside the AC path.
    if (cudaEventRecord(slot.forked, slot.stream) != cudaSuccess ||
        cudaStreamWaitEvent(slot.dc_stream, slot.forked, 0) != cudaSuccess ||
        !dc_group_stats(d.dc, d.quant_field, d.acs, d.ytox_map, d.ytob_map, width, height,
                        d.dc_stats_scratch, d.dc_group_hist, d.fb_pos, d.fbc, slot.dc_stream) ||
        !build_dc_group_blobs_device(width, height, d.dc_fragments, initialize_field, d.quant_field,
                                     d.dc_group_hist,
                                     d.dc_group_hist + 2 * num_dc * AC_HISTOGRAM_SIZE, d.fbc,
                                     d.dc_depth, d.dc_bits, d.am_depth, d.am_bits, d.pre, d.pre_off,
                                     d.pre_bits, d.mid, d.mid_off, d.mid_bits, slot.dc_stream) ||
        !dc_encode_groups(d.dc, width, height, d.quant_field, d.acs, d.ytox_map, d.ytob_map,
                          d.fb_pos, d.fbc, d.dc_depth, d.dc_bits, d.am_depth, d.am_bits, d.pre,
                          d.pre_off, d.pre_bits, d.mid, d.mid_off, d.mid_bits, d.dc_scratch,
                          d.dc_body, section_capacities(width, height).dc_groups, d.dc_sizes,
                          d.dc_offsets, slot.dc_stream) ||
        cudaMemcpyAsync(slot.dc_sizes.data(), d.dc_sizes, num_dc * sizeof(std::uint32_t),
                        cudaMemcpyDeviceToHost, slot.dc_stream) != cudaSuccess ||
        cudaEventRecord(slot.dc_sizes_copied, slot.dc_stream) != cudaSuccess) {
        return false;
    }

    // Each slot finishes its own transform counts before merging in submission order.
    if (submitted == 0) {
        if (cudaMemcpyAsync(order_history, d.local_order, sizeof(*order_history),
                            cudaMemcpyDeviceToDevice, slot.stream) != cudaSuccess)
            return false;
    } else {
        if (cudaStreamWaitEvent(slot.stream, slots[(submitted - 1) % depth].layout_copied, 0) !=
            cudaSuccess)
            return false;
        constexpr unsigned words = sizeof(CoeffOrderStats) / sizeof(unsigned);
        accumulate_order_statistics<<<(words + 255) / 256, 256, 0, slot.stream>>>(
            reinterpret_cast<unsigned*>(order_history),
            reinterpret_cast<const unsigned*>(d.local_order), words);
    }
    if (!entropy_model.reserve(sizeof(AcClustering)))
        return false;
    auto model = reinterpret_cast<AcClustering*>(entropy_model.data());
    const bool refresh =
        submitted == 2 || submitted == 4 || submitted == 8 || (submitted && submitted % 16 == 0);
    if ((submitted == 0 || refresh) && !ac_coeff_orders(order_history, orders, slot.stream))
        return false;
    if (submitted == 0 &&
        cudaMemsetAsync(order_history, 0, sizeof(*order_history), slot.stream) != cudaSuccess)
        return false;
    if (refresh) {
        constexpr size_t words = sizeof(CoeffOrderStats) / 4;
        age_histograms<<<(words + 255) / 256, 256, 0, slot.stream>>>(
            reinterpret_cast<unsigned*>(order_history), words);
    }
    auto st = slot.stream;
    if (!slot.raw_gpu.reserve(ac_max_raw_words(width, height) * 8))
        return false;
    auto raw = reinterpret_cast<uint64_t*>(slot.raw_gpu.data());
    if (!ac_build_histogram(d.ac, d.acs, d.nz_grid, d.nz_exact, orders, width, height,
                            d.context_hist, d.item_sizes, d.token_records, d.ac_counters, arch,
                            st) ||
        !ac_cluster_contexts(d.context_hist, d.cluster_scratch, model, st, submitted % 16 != 0) ||
        !ac_token_layout(d.item_sizes, width, height, d.layout_scratch, d.ac_counters, d.chunk_base,
                         d.layout, raw, st) ||
        !ac_pack_tokens(d.acs, d.token_records, width, height, model->context_map, d.item_sizes,
                        d.chunk_base, d.layout, 0, num_ac, reinterpret_cast<uint16_t*>(d.body), raw,
                        d.ac_counters, st) ||
        cudaMemcpyAsync(slot.ac_lengths.data(), d.layout, (3 * num_ac + 2) * 4,
                        cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(slot.calibration.data(), d.calibration, sizeof(QuantCalibration),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(slot.clustering.data(), model, sizeof(*model), cudaMemcpyDeviceToHost,
                        st) != cudaSuccess ||
        cudaMemcpyAsync(slot.coeff_orders.data(), orders, sizeof(*orders), cudaMemcpyDeviceToHost,
                        st) != cudaSuccess ||
        cudaEventRecord(slot.layout_copied, st) != cudaSuccess ||
        cudaEventRecord(slot.ac_complete, st) != cudaSuccess)
        return false;
    return true;
}

void FrameEncoder::State::drive(size_t count) {
    FrameCodeWriter writer(count);
    // A failure shows in the frames' CUDA calls.
    cudaSetDevice(device);
    std::unique_lock<std::mutex> lock{mutex};
    for (;;) {
        submitted_cv.wait(lock, [this] { return claimed != submitted || stop; });
        if (claimed == submitted) {
            return;
        }
        const std::uint64_t frame{claimed++};
        lock.unlock();
        Slot& slot{slots[frame % depth]};
        const EncodeResult result{writer.write(slot)};
        lock.lock();
        slot.result = result;
        slot.finished = frame;
        completed_cv.notify_one();
    }
}

EncodeResult FrameCodeWriter::write(Slot& slot) {
    const std::size_t width{slot.width};
    const std::size_t height{slot.height};
    const std::size_t num_ac{bitstream::ac_group_count(width, height)};
    const std::size_t num_dc{bitstream::dc_group_count(width, height)};
    const SectionCapacities caps{section_capacities(width, height)};
    StageTiming entropy{"entropy", 0, 0.0, 0.0};
    StageTiming assembly{"assembly", 0, 0.0, 0.0};

    if (cudaEventSynchronize(slot.layout_copied) != cudaSuccess) {
        return ENCODE_FAILED;
    }
    entropy.gpu_us =
        std::chrono::duration<double, std::micro>(Clock::now() - slot.entropy_start).count();
    const Clock::time_point entropy_cpu_start{Clock::now()};
    const QuantCalibration& calibration{*slot.calibration.data()};
    if (dc_global.empty() || calibration.global_scale != dc_params.global_scale ||
        calibration.quant_dc != dc_params.quant_dc) {
        dc_params = {calibration.global_scale, calibration.quant_dc};
        dc_global = bitstream::build_dc_global(dc_params);
    }

    using namespace bitstream;
    // The layout: num_ac + 1 token offsets, num_ac + 1 raw word offsets, num_ac raw bit counts
    auto st = slot.stream;
    auto off = slot.ac_lengths.data();
    auto rb = off + 2 * (num_ac + 1);
    auto& model = *slot.clustering.data();
    AcGlobalBuilder builder(model, *slot.coeff_orders.data(), num_ac, code);
    workers.run([&](size_t t) {
        if (t == 0)
            builder.build_coeff_orders();
        if (t == 1 || workers.size() == 1)
            builder.build_context_map();
        for (size_t c = t; c < model.num_clusters; c += workers.size())
            builder.build_cluster(c);
    });
    ac_global = builder.finish();
    // The streams are coded on the device, each into a word slot that holds its worst case, and
    // placed one after another there: only the coded bytes come back.
    slot_end.resize(num_ac);
    std::size_t used{0};
    for (std::size_t i{0}; i < num_ac; ++i) {
        used +=
            coded_stream_capacity_words(TokenStream{nullptr, off[i + 1] - off[i], nullptr, rb[i]});
        slot_end[i] = used;
    }
    // The code tables and slot ends lead the arena, staged in pinned memory laid out alike so that
    // one copy uploads them; the arena is sized once for any frame of this size, as growing it
    // would stall the device.
    const auto carve = [&](ArenaCarver& carver, std::size_t num_entries,
                           std::size_t reverse_map_size, std::size_t num_words) {
        return std::tuple{carver.take<AnsEntryCode>(code.use_prefix_code ? 0 : num_entries),
                          carver.take<std::uint16_t>(reverse_map_size),
                          carver.take<PrefixEntryCode>(code.use_prefix_code ? num_entries : 0),
                          carver.take<std::size_t>(num_ac),
                          carver.take<std::uint64_t>(num_words),
                          carver.take<DeviceCodedStream>(num_ac),
                          carver.take<std::uint32_t>(num_ac),
                          carver.take<std::uint8_t>(8 * num_words)};
    };
    ArenaCarver worst{0};
    const std::size_t worst_words{
        (32 * num_ac + 16 * ac_max_tokens(width, height) + 64 * ac_max_raw_words(width, height)) /
            64 +
        3 * num_ac};
    const std::size_t worst_tables{reinterpret_cast<std::uintptr_t>(std::get<4>(
        carve(worst, std::size_t{1} << 16, AC_MAX_CLUSTERS * ANS_TAB_SIZE, worst_words)))};
    const std::size_t num_entries{code.use_prefix_code ? code.prefix.size() : code.ans.size()};
    ArenaCarver tables{0};
    const std::size_t table_bytes{reinterpret_cast<std::uintptr_t>(
        std::get<4>(carve(tables, num_entries, code.reverse_map.size(), 0)))};
    if (!slot.coding.reserve(worst.size()) || !slot.coding_tables.reserve(worst_tables) ||
        !slot.ac_sizes.reserve(num_ac)) {
        return ENCODE_FAILED;
    }
    ArenaCarver staging{reinterpret_cast<std::uintptr_t>(slot.coding_tables.data())};
    const auto host{carve(staging, num_entries, code.reverse_map.size(), 0)};
    std::copy(code.ans.begin(), code.ans.end(), std::get<0>(host));
    std::copy(code.reverse_map.begin(), code.reverse_map.end(), std::get<1>(host));
    std::copy(code.prefix.begin(), code.prefix.end(), std::get<2>(host));
    std::copy(slot_end.begin(), slot_end.end(), std::get<3>(host));
    ArenaCarver carver{reinterpret_cast<std::uintptr_t>(slot.coding.data())};
    const auto [ans, reverse_map, prefix, ends, words, coded, sizes, ac_bytes] =
        carve(carver, num_entries, code.reverse_map.size(), used);
    const DeviceTokenCode device_code{
        code.use_prefix_code, ans, reverse_map, prefix,
        static_cast<std::uint32_t>(code.reverse_map.size() / ANS_TAB_SIZE)};
    const DeviceTokenStreams device_streams{
        reinterpret_cast<const std::uint16_t*>(slot.device.body),
        reinterpret_cast<const std::uint64_t*>(slot.raw_gpu.data()), slot.device.layout,
        static_cast<std::uint32_t>(num_ac)};
    if (cudaMemcpyAsync(slot.coding.data(), slot.coding_tables.data(), table_bytes,
                        cudaMemcpyHostToDevice, st) != cudaSuccess ||
        !code_token_streams_device(device_code, device_streams, ends, words, coded, sizes, ac_bytes,
                                   st) ||
        cudaMemcpyAsync(slot.ac_sizes.data(), sizes, num_ac * sizeof(std::uint32_t),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaEventRecord(slot.ac_coded, st) != cudaSuccess ||
        cudaEventSynchronize(slot.ac_coded) != cudaSuccess) {
        return ENCODE_FAILED;
    }
    const std::uint32_t* lengths{slot.ac_sizes.data()};
    const size_t ac_total{std::accumulate(lengths, lengths + num_ac, size_t{0})};
    if (cudaEventSynchronize(slot.dc_sizes_copied) != cudaSuccess)
        return ENCODE_FAILED;
    entropy.cpu_us = us_since(entropy_cpu_start);
    auto assembly_start = Clock::now();
    const size_t dc_total =
        std::accumulate(slot.dc_sizes.data(), slot.dc_sizes.data() + num_dc, size_t{0});
    if (dc_total > caps.dc_groups)
        return ENCODE_FAILED;
    section_sizes.clear();
    section_sizes.push_back(dc_global.size());
    section_sizes.insert(section_sizes.end(), slot.dc_sizes.data(), slot.dc_sizes.data() + num_dc);
    section_sizes.push_back(ac_global.size());
    section_sizes.insert(section_sizes.end(), lengths, lengths + num_ac);
    auto head = bitstream::build_codestream_head(width, height, section_sizes);
    size_t total = head.size() + dc_global.size() + dc_total + ac_global.size() + ac_total;
    auto framing = bitstream::container_framing(total);
    total += framing.size();
    if (total > slot.out_capacity)
        return {EncodeStatus::BUFFER_TOO_SMALL, total};
    auto p = std::copy(framing.begin(), framing.end(), slot.out_file);
    p = std::copy(head.begin(), head.end(), p);
    p = std::copy(dc_global.begin(), dc_global.end(), p);
    if (cudaMemcpyAsync(p, slot.device.dc_body, dc_total, cudaMemcpyDeviceToHost, st) !=
        cudaSuccess)
        return ENCODE_FAILED;
    p = std::copy(ac_global.begin(), ac_global.end(), p + dc_total);
    if (cudaMemcpyAsync(p, ac_bytes, ac_total, cudaMemcpyDeviceToHost, st) != cudaSuccess)
        return ENCODE_FAILED;
    if (cudaStreamSynchronize(st) != cudaSuccess)
        return ENCODE_FAILED;
    if (slot.stats != nullptr) {
        assembly.cpu_us = us_since(assembly_start);
        slot.stats->push_back(entropy);
        slot.stats->push_back(assembly);
    }
    return {EncodeStatus::OK, total};
}

FrameEncoder::FrameEncoder(std::int32_t device_ordinal, GpuArch arch, std::size_t worker_threads,
                           std::size_t pipeline_depth)
    : state_{std::make_unique<State>(device_ordinal, arch, worker_threads, pipeline_depth)} {
    assert(pipeline_depth >= 1);
}

FrameEncoder::~FrameEncoder() = default;

std::size_t FrameEncoder::pipeline_depth() const {
    return state_->depth;
}

std::size_t FrameEncoder::in_flight() const {
    const std::lock_guard<std::mutex> lock{state_->mutex};
    return static_cast<std::size_t>(state_->submitted - state_->received);
}

bool FrameEncoder::submit(const std::uint8_t* luma, std::size_t luma_pitch,
                          const std::uint8_t* chroma, std::size_t chroma_pitch,
                          cudaStream_t input_stream, std::size_t width, std::size_t height,
                          float distance, std::uint8_t* out_file, std::size_t out_capacity,
                          std::vector<StageTiming>* stats) {
    assert(in_flight() < pipeline_depth());
    State& s{*state_};
    if (bitstream::ac_group_count(width, height) <= 1) {
        return false;
    }
    Slot& slot{s.slots[s.submitted % s.depth]};
    // The slot's previous frame has completed, but after a failure its device
    // work may still be running.
    if (cudaSetDevice(s.device) != cudaSuccess || !slot.init() ||
        (slot.result.status != EncodeStatus::OK && !slot.wait_idle())) {
        return false;
    }
    if (slot.width != width || slot.height != height || slot.result.status != EncodeStatus::OK) {
        slot.field_distance = 0;
    }
    if (slot.result.status != EncodeStatus::OK) {
        slot.model_generation = UINT64_MAX;
    }
    slot.width = width;
    slot.height = height;
    slot.out_file = out_file;
    slot.out_capacity = out_capacity;
    slot.stats = stats;
    slot.result = ENCODE_FAILED;
    if (!s.enqueue_frame(slot, luma, luma_pitch, chroma, chroma_pitch, input_stream, distance)) {
        return false;
    }
    {
        const std::lock_guard<std::mutex> lock{s.mutex};
        ++s.submitted;
    }
    s.submitted_cv.notify_all();
    return true;
}

EncodeResult FrameEncoder::receive() {
    assert(in_flight() > 0);
    State& s{*state_};
    std::unique_lock<std::mutex> lock{s.mutex};
    s.completed_cv.wait(lock,
                        [&s] { return s.slots[s.received % s.depth].finished == s.received; });
    const EncodeResult result{s.slots[s.received % s.depth].result};
    ++s.received;
    return result;
}

}  // namespace cujpegxl
