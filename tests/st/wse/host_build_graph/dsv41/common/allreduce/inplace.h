/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */
#pragma once
#include "../peer.h"

namespace allreduce {
template <unsigned Rows, unsigned Cols, unsigned Stride>
struct Fp32View {
    // Each row is a single short vector or a sequence of complete 32-column vectors.
    static_assert(Rows && Cols && Stride >= Cols && (Cols <= 32 || Cols % 32 == 0));
    float *data;
};
namespace inplace {
template <unsigned Width>
using Chunk = pto::VecTileM32<float, 1, 32, 1, Width>;
template <unsigned Width>
using Memory = pto::global_tensor<float, pto::RowMajor<1, Width, 32>>;

template <unsigned Rank, unsigned Members, unsigned Width>
__attribute__((always_inline)) inline void accumulate(
    const peer::Group &group, float *local, Chunk<Width> &previous, Chunk<Width> &input, Chunk<Width> &sum, bool publish
) {
    constexpr unsigned bytes = Width * sizeof(float);
    Memory<Width> source(reinterpret_cast<float *>(group.peer_address(Rank, reinterpret_cast<uint64_t>(local), bytes)));
    pto::TLOAD(input, source);
    pto::TADD(sum, previous, input);
    if constexpr (Rank + 1 < Members) accumulate<Rank + 1, Members, Width>(group, local, sum, input, previous, publish);
    else {
        Memory<Width> owner(local);
        pto::TSTORE(owner, sum);
        if (publish) group.publish(local, bytes);
    }
}
}  // namespace inplace

enum class Phase { Reduce, Gather, Complete };

// Members denotes all receivers. A single destination still joins both barriers with every rank.

template <unsigned Rows, unsigned Cols, unsigned Stride, unsigned Members = 36>
__attribute__((noinline)) void sum_inplace(
    const peer::Group &group, Fp32View<Rows, Cols, Stride> tile, Phase phase = Phase::Complete,
    unsigned first_owner = 0, unsigned destination = Members
) {
    static_assert(
        Members == 8 || Members == 32 || Members == 36 || Members == 40 || Members == 64 || Members == 80 ||
        Members == 128 || Members == 144
    );
    if (group.size() != Members || group.rank() >= Members || first_owner >= Members || destination > Members ||
        (!group.is_local() && phase == Phase::Complete))
        __builtin_trap();
    constexpr unsigned width = Cols < 32 ? Cols : 32;
    constexpr unsigned bytes = width * sizeof(float);
    constexpr unsigned per_row = Cols / width;
    if (phase != Phase::Gather) {
        if (group.has_barrier()) group.sync();
        const bool publish = group.endpoints && !group.is_local() &&
                             (destination == Members || group.endpoints[destination].device_id != group.device_id);
        // Rotate chunk ownership independently of the logical order of the FP32 sum.
        const unsigned first_chunk = (group.rank() + Members - first_owner) % Members;
        for (unsigned chunk = first_chunk; chunk < Rows * per_row; chunk += Members) {
            auto *local = tile.data + (chunk / per_row) * Stride + (chunk % per_row) * 32;
            // Reuse three tiles across the unrolled reduction to bound the simulator PE stack.
            inplace::Chunk<width> first, input, sum;
            inplace::Memory<width> source(
                reinterpret_cast<float *>(group.peer_address(0, reinterpret_cast<uint64_t>(local), bytes))
            );
            pto::TLOAD(first, source);
            inplace::accumulate<1, Members, width>(group, local, first, input, sum, publish);
        }
        if (group.has_barrier()) group.sync();
    }
    if (phase != Phase::Reduce) {
        const unsigned chunks = destination == Members || destination == group.rank() ? Rows * per_row : 0;
        for (unsigned chunk = 0; chunk < chunks; ++chunk) {
            const unsigned owner = (first_owner + chunk) % Members;
            if ((group.is_local() || group.endpoints) && owner == group.rank()) continue;
            auto *local = tile.data + (chunk / per_row) * Stride + (chunk % per_row) * 32;
            inplace::Chunk<width> sum;
            const auto address = group.peer_address(owner, reinterpret_cast<uint64_t>(local), bytes);
            inplace::Memory<width> from(reinterpret_cast<float *>(address));
            inplace::Memory<width> to(local);
            pto::TLOAD(sum, from);
            pto::TSTORE(to, sum);
        }
        if (group.has_barrier()) group.sync();
    }
}
}  // namespace allreduce
