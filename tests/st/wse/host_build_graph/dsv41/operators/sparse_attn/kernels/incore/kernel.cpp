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

#include "../../../../common/exchange/indexed_rows.h"
#include "../../../../common/linx_core_context.h"
#include "../../../../common/sparse_attn/kernel.cpp"
#include "../orchestration/layout.h"
#include "tensor.h"

namespace {
uint64_t sparse_bytes(int64_t value) { return reinterpret_cast<const Tensor *>(value)->nbytes(); }

template <class T>
T *sparse_tensor(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<T *>(tensor.buffer.addr + tensor.start_offset * get_element_size(tensor.dtype));
}

// The two halves consume the same ordered list. Each row has exactly one home-GM reader.
void deliver_cache(
    int64_t *args, const uint64_t *meta, uint8_t *local, unsigned lane, unsigned pe, const wse::BlockGroup &block
) {
    const unsigned length = meta[5];
    const uint64_t role = meta[6];
    const unsigned first = (role >> 8) & 1023;
    const unsigned visible = role >> 18;
    const auto selected = visible > 512 ? 512 : visible;
    if (!lane || length > 128 || first != 128 * (lane - 1) ||
        length != (selected <= first      ? 0 :
                   selected - first < 128 ? selected - first :
                                            128))
        __builtin_trap();
    if (visible > 65536 || meta[5] != length || sparse_bytes(args[8]) != (role & 4 ? 80 : 1)) __builtin_trap();
    if (!length) {
        if (role & 4) __builtin_trap();
        return;
    }
    auto pair = wse::init_group(args, sparse_attn_layout::PAIR_GROUP + (role & 1));
    pipe_sync();
    pair.sync();
    if (role & 4) {
        const auto *table = sparse_tensor<peer::Endpoint>(args[8]);
        if (table[0].extent != 4 * (1 + selected) || table[1].extent != 320 * length ||
            meta[3] != (visible + 127) / 128 || sparse_bytes(args[10]) != 4 * meta[3] || meta[4] > UINT64_MAX / 320 ||
            sparse_bytes(args[5]) != meta[4] * 320 ||
            bool(role & 128) != (table[0].core_id == static_cast<unsigned>(get_core_id())) ||
            table[1].core_id == static_cast<unsigned>(get_core_id()))
            __builtin_trap();
        const auto offset = 4 * (first + 1);
        const uint32_t *indices;
        if (role & 128) {
            indices = reinterpret_cast<const uint32_t *>(exchange::range(table[0], offset, 4 * length));
        } else {
            auto *rows = local + 128 * 320;
            exchange::gather_segment(pe, rows, table[0], offset, 4 * length);
            pipe_sync();
            block.sync();
            indices = reinterpret_cast<const uint32_t *>(rows);
        }
        const auto *pages = sparse_tensor<uint32_t>(args[10]);
        const auto *pool = sparse_tensor<uint8_t>(args[5]);
        for (unsigned j = length < 4 ? 0 : pe; j < length; j += length < 4 ? 1 : 4) {
            const uint32_t id = indices[j];
            if (id >= visible || id / 128 >= meta[3]) __builtin_trap();
            const uint64_t source = uint64_t(pages[id / 128]) * 128 + id % 128;
            exchange::multicast_indexed_row(pool, meta[4], source, 320, local, table[1], j, length, pe);
        }
    }
    pipe_sync();
    pair.sync();
}
}  // namespace

static void execute_sparse_attn_native(int64_t *args) {
    using namespace sparse_attn_layout;
    auto *workspace = sparse_tensor<uint8_t>(args[0]);
    const auto *meta = reinterpret_cast<const uint64_t *>(workspace + META);
    auto *query = meta[0] ? reinterpret_cast<BF *>(workspace + QUERY) : sparse_tensor<BF>(args[1]);
    auto *query_src = meta[0] ? sparse_tensor<BF>(args[1]) : nullptr;
    if (query_src && !meta[1]) __builtin_trap();
    auto block = wse::init_block_group(args);
    auto barrier = wse::init_group(args, args[FIELDS + 1]);
    const unsigned rank = args[FIELDS], pe = get_pe_id(args);
    const bool paged = meta[2] == 2;
    const unsigned root = paged ? (meta[6] >> 3) & 7 : 0;
    if (rank >= 5 || root >= 5 || meta[2] > 2) __builtin_trap();
    uint64_t bases[5];
    for (unsigned i = 0; i < 5; ++i)
        bases[i] = args[FIELDS + 2 + i];
    const uint64_t end = rank == root ? WORKSPACE_BYTES : GATHERED_O;
    peer::Group lane{workspace, end, rank, 5, bases, &barrier};
    sparse_attn_op::ThreadGroups groups[] = {{block, lane}, {block, lane}, {block, lane}, {block, lane}};
    auto *window = sparse_tensor<uint8_t>(args[4]);
    auto *cache = sparse_tensor<uint8_t>(args[5]);
    auto *positions = sparse_tensor<int32_t>(args[3]);
    unsigned count = meta[5], mode = meta[6];
    auto *temporary = workspace + PARTIAL_O;
    const float *mask = nullptr;
    if (paged) {
        const uint64_t extra = rank ? (meta[6] & 4 ? PAIR_BYTES : 0) : 512 + 4 * meta[7];
        if (meta[0] != 1 || meta[1] != 1 || meta[7] > 128 || (rank && meta[7]) ||
            sparse_bytes(args[0]) != end + SINK_BYTES + MASK_BYTES + extra ||
            sparse_tensor<uint8_t>(args[2]) != workspace + end || sparse_bytes(args[1]) != 32768 ||
            (!rank && (meta[5] != 128 || sparse_bytes(args[4]) != 256 * 544)))
            __builtin_trap();
        mask = reinterpret_cast<const float *>(workspace + end + SINK_BYTES);
        if (rank) {
            deliver_cache(args, meta, temporary, rank, pe, block);
            cache = temporary;
            mode = 2;
        } else {
            if (meta[6] & 64) {
                if (meta[7] > 128) __builtin_trap();
                for (unsigned j = pe; j < meta[7]; j += 4) {
                    const uint32_t row = positions[j];
                    if (row >= 256) __builtin_trap();
                    exchange::copy_bytes(temporary + 544 * j, window + 544 * row, 544);
                }
                pipe_sync();
                block.sync();
                window = temporary;
            }
            positions = sparse_tensor<int32_t>(args[7]);
            count = 128;
            mode = 0;
        }
    } else if (meta[2]) {
        if (rank) {
            if (!meta[7]) __builtin_trap();
            count = *sparse_tensor<uint32_t>(args[9]);
            cache = sparse_tensor<uint8_t>(args[8]);
            mode = 2;
        } else {
            positions = sparse_tensor<int32_t>(args[7]);
            count = 128;
            mode = 0;
        }
    } else if (meta[3]) {
        exchange::gather_rows(
            pe, 1, 1, exchange::UniformColumns{256 * 544},
            [&](unsigned, uint64_t) {
                return window;
            },
            workspace + meta[3]
        );
        pipe_sync();
        block.sync();
        window = workspace + meta[3];
    }
    execute(
        query, query_src, sparse_tensor<float>(args[2]), positions, count, mode,
        reinterpret_cast<float *>(workspace + ALL_STATS), reinterpret_cast<float *>(temporary),
        rank == root ? reinterpret_cast<float *>(workspace + GATHERED_O) : nullptr,
        rank == root ? reinterpret_cast<BF *>(workspace + OUTPUT) : nullptr,
        reinterpret_cast<BF *>(workspace + KV_BLOCK), window, cache, root, mask, meta[2] == 1, groups
    );
}

extern "C" void execute_sparse_attn(int64_t *args) {
    operator_linx::invoke(args, [&] {
        execute_sparse_attn_native(args);
    });
}
extern "C" void kernel_entry(int64_t *args) { execute_sparse_attn(args); }
