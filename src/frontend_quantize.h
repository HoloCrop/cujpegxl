// Copyright (c) 2026 Martino Pilia
// SPDX-License-Identifier: BSD-3-Clause

#ifndef CUJPEGXL_SRC_FRONTEND_QUANTIZE_H_
#define CUJPEGXL_SRC_FRONTEND_QUANTIZE_H_

#include <cstddef>
#include <cstdint>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include "coeff_order.h"
#include "quant_calibration.h"

namespace cujpegxl {

// Quantizes the FP16 DCT8 coefficients of a YCbCr 4:2:2 frame, one 64x64 pixel
// tile per CUDA block, into int16 AC (three planes of 64 coefficients per 8x8
// block) and int32 DC (three planes, one per 8x8 block). Every block is coded as
// a DCT8; `acs` is not read. Chroma AC is coded for the even block columns only
// and is not written for the odd ones. The chroma is quantized directly, so
// `ytox_map`/`ytob_map` (ceil(width/64) * ceil(height/64) int8) are cleared to
// zero. Each DC is the block's DC coefficient under the DC quantizer, rounded
// half to even; the AC rounds at fitted thresholds, not to nearest. The
// per-block quantizer strength is quant_field[block] * global_scale. `coeffs`
// (three channel-major FP16 planes, see encode_frontend), `quant_field` and
// `calibration` are device inputs.
//
// Also produces the AC non-zero counts consumed by the AC entropy coder, as
// three int32 planes of one entry per 8x8 block in the channel order of `ac`:
// `nz_exact` holds each block's number of non-zero quantized AC coefficients
// in its low 16 bits and the block's entropy context above them, and `nz_grid`
// the count alone (the neighbor-prediction input). `order_stats` (device)
// receives the counts the coefficient orders are computed from.
// Deterministic. Enqueues on `stream` without waiting; returns false on a CUDA
// error.
bool quantize_residual(const __half* coeffs, const std::int8_t* acs,
                       const std::int32_t* quant_field, const QuantCalibration* calibration,
                       std::size_t width, std::size_t height, std::int8_t* ytox_map,
                       std::int8_t* ytob_map, std::int16_t* ac, std::int32_t* dc,
                       std::int32_t* nz_exact, std::int32_t* nz_grid, CoeffOrderStats* order_stats,
                       cudaStream_t stream);

// A nonnegative phase accumulates one in sixteen tiles into the scan history.
void select_pair_precision(const __half* coeffs, unsigned bw, unsigned bh, int* field,
                           int* base_field, const QuantCalibration* calibration,
                           cudaStream_t stream);

bool quantize_scan_residual(const __half* coeffs, const std::int8_t* acs,
                            const std::int32_t* quant_field, const QuantCalibration* calibration,
                            std::size_t width, std::size_t height, std::int8_t* ytox_map,
                            std::int8_t* ytob_map, std::int16_t* ac, std::int32_t* dc,
                            std::int32_t* nz_exact, std::int32_t* nz_grid,
                            CoeffOrderStats* order_stats, cudaStream_t stream, int sample_phase);

}  // namespace cujpegxl

#endif  // CUJPEGXL_SRC_FRONTEND_QUANTIZE_H_
