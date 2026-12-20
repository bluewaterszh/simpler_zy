# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""L3 private MLA/window with the real L2 selection and main cache."""

import numpy as np

from .....common import fixed_global_regions as storage
from .....common import host_binding
from .....common.deployment import SOURCE_REVISION, require_die
from .....common.sparse_attn.fetch import fetch_attention
from .....common.tensor_transfer import Endpoint
from ....fixed_frames import reserve
from ....l0_swa.program import create_binding, input_window, output_ffn
from ....l2_c2_full.kernels.orchestration.publication import borrow_selection
from ....retirement import deployment

MIB = 1024 * 1024


def _reuse_frames(binding, inputs, child, core):
    if core % 3 != 2:
        yield "attention", 11 * MIB, MIB


def deploy(
    worker,
    inputs,
    *,
    built,
    build_dir,
    device_ids=(0, 1, 2, 3),
    global_offset=160 * MIB,
    config=None,
    stage_placements=None,
    pto_isa_root=None,
):
    inputs = vars(inputs) if not isinstance(inputs, dict) else inputs
    incoming = inputs["incoming"]
    native = incoming.get("resident")
    if native is not None:
        if (
            native["worker"] is not worker
            or native["layer"] != 2
            or native["source_revision"] != SOURCE_REVISION
            or native["completion"] is not native["storage"].completion
        ):
            raise ValueError("L3 resident input requires this Worker's actual source L2 outputs")
        if tuple(native["device_ids"]) != tuple(device_ids) or native["storage"].worker is not worker:
            raise ValueError("L3 resident predecessor storage belongs to another placement or Worker")
        if not np.array_equal(native["table"], incoming["table"]):
            raise ValueError("L3 resident pool page table differs from the golden-bound predecessor")
        if native["selection_run_id"] != native["pool_run_id"]:
            raise ValueError("L3 selection and main cache originate from different L2 runs")
    elif not incoming.get("provenance"):
        raise ValueError("L3 file-backed inputs require verified predecessor provenance")
    binding = create_binding(
        worker,
        built=built,
        stage_placements=stage_placements,
        build_dir=build_dir,
        device_ids=device_ids,
        global_offset=global_offset,
        config=config,
        pto_isa_root=pto_isa_root,
    )
    with borrow_selection(binding, native) as source, deployment(binding):
        if source is not None:
            memories = require_die(worker, device_ids)
            fixed = [
                (name, Endpoint(memory.get_base_addr(coreid=core) + offset, size, child, core, device_ids[child]))
                for child, memory in enumerate(memories)
                for core in range(30)
                for name, offset, size in _reuse_frames(binding, inputs, child, core)
            ]
            storage.preflight(worker, (storage.region(name, ep.address, ep.nbytes) for name, ep in fixed))
            host_binding.validate(memories, device_ids, live=list(enumerate(source.roots)), writes=fixed)
        reserve(binding, inputs, _reuse_frames)
        front = input_window(binding, inputs)
        linked = {}
        for token in range(8):
            for half in range(2):
                for lane in range(5):
                    owner = 30 * (token // 2) + 6 * lane + 3 * (token % 2) + half
                    linked[token, half, lane] = dict(
                        query=front.outputs["query"][owner],
                        window=front.outputs["window"][owner],
                        query_compact=True,
                    )
        sparse = dict(inputs["attention"], cache_bindings=linked, table=incoming["table"])
        if source is None:
            sparse.update(pool=incoming["pool"], ids=incoming["ids"])
        else:
            sparse.update(
                pool_binding=source.homes,
                pool_slots=source.shape[0],
                selection_sources=source.roots,
                table=np.frombuffer(source.page_bytes, "<u4"),
            )
        attention = fetch_attention(
            worker,
            sparse,
            device_ids=device_ids,
            workspace_offset=11 * MIB,
            gather=True,
            global_offset=binding.next_global_offset,
        )
        binding.stages["reuse"] = attention
        binding.next_global_offset = attention.next_global_offset
        handles = built["reuse"].register(worker, attention)
        config = binding.config_for("reuse")
        binding.calls.keep(handles["fetch"], handles["attention"], *handles["exchange"].values())
        attention.validate()
        binding.complete(
            binding.calls.submit(
                lambda orch, _args, _config: attention.launch(orch, handles, config), readers=(attention.image,)
            ),
            registrations=(handles["fetch"], handles["attention"], *handles["exchange"].values()),
        )
    with deployment(binding):
        output_ffn(binding, dict(inputs, front=front, attention=attention.output_endpoints))
        binding.outputs["window"] = tuple(front.outputs["window"][r] for r in sorted(front.outputs["window"]))
        binding.predecessor = native if native is not None else tuple(incoming["provenance"])
        return binding
