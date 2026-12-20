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
#include <array>
#include <stdexcept>
#include "../../../../common/core_placement.h"
#include "../../../../common/orchestration/composition.h"

namespace dsv41::q {
inline constexpr unsigned Fields = 3, Scalars = 3 + CoreListWords;

inline void submit(const ChipTaskArgs &a) {
    const auto count = a.scalar<unsigned>(0), stage = a.scalar<unsigned>(1);
    if (count > 30 || (stage != 1 && stage != 2) || a.tensor_count() != count * Fields || a.scalar_count() != Scalars)
        throw std::invalid_argument("invalid Q projection or postprocessing arguments");
    if (!count) return;
    const CoreList cores(a, 3);
    std::array<CoreTaskArgs, 30> blocks;
    std::array<std::array<Tensor, Fields>, 30> views;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned i = 0; i < count; ++i) {
        auto &v = views[i];
        for (unsigned f = 0; f < Fields; ++f) {
            v[f] = a.tensor(Fields * i + f).ref();
            v[f].manual_dep = true;
        }
        blocks[i].add_inout(v[0]);
        blocks[i].add_input(v[1]);
        blocks[i].add_input(v[2]);
        blocks[i].add_scalar(stage);
        launch.placement.emplace_back(cores.core_at(i));
        launch.block_args.push_back(&blocks[i]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    orchestration::submit(a.scalar<unsigned>(2), invocation, launch);
}

inline orchestration::Tasks
deploy(orchestration::Composition &graph, const ChipTaskArgs &args, const orchestration::Tasks &incoming = {}) {
    if (!args.scalar<unsigned>(0)) {
        submit(args);
        return {};
    }
    return graph.call(args, submit, incoming);
}
}  // namespace dsv41::q
