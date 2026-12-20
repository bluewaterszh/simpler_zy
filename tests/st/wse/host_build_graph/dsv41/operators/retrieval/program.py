# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compile, prepare and invoke the shared Scan computation."""

from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import fixed_global_regions as storage
from ...common import host_binding
from ...common.deployment import CORE_LIST_WORDS
from ...common.exchange.native import upload
from .kernels.orchestration import deploy as deployment
from .kernels.orchestration.layout import BLOCKS, FIELDS

HERE = Path(__file__).parent
BLOCK_SIGNATURE = (D.INOUT,) + (D.IN,) * (FIELDS - 1)
TENSOR_SIGNATURE = BLOCK_SIGNATURE * BLOCKS


def children(*, build_dir, pto_isa_root=None):
    work_dir = Path(build_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    compiler = KernelCompiler("wsesim")
    core = CoreCallable.build(
        signature=[*BLOCK_SIGNATURE, D.SCALAR],
        binary=compiler.compile_incore(
            str(HERE / "kernels/incore/kernel.cpp"),
            core_type="",
            build_dir=str(work_dir),
            pto_isa_root=str(pto_isa_root) if pto_isa_root else None,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return [(138, core)]


def build_program(work_dir, *, pto_isa_root=None):
    kernels = children(build_dir=work_dir, pto_isa_root=pto_isa_root)
    return ChipCallable.build(
        signature=[*TENSOR_SIGNATURE, *([D.SCALAR] * CORE_LIST_WORDS)],
        func_name="aicpu_orchestration_entry",
        config_name="aicpu_orchestration_config",
        binary=KernelCompiler("wsesim").compile_orchestration(
            "host_build_graph", str(HERE / "kernels/orchestration/orchestration.cpp"), build_dir=str(work_dir)
        ),
        children=kernels,
    )


def prepare(worker, inputs, *, mode, device_ids=deployment.DEVICE_IDS, workspace_offset=0, global_offset=0, front=None):
    plan = deployment.plan_scan(worker, inputs, mode=mode, device_ids=device_ids, workspace_offset=workspace_offset)
    plan.preflight(global_offset, replacing=True)
    with host_binding.preparation(worker, None, front) as batch:
        bound = deployment.prepare(batch, plan, global_offset=global_offset)
    try:
        if bound.pool_upload is not None:
            bound.pool_upload.publish(worker, upload)
            bound.pool_upload = None
        if front is None:
            for image, _ in bound.images:
                image.retire_with(batch)
        return bound
    except BaseException:
        host_binding.rollback_batch(batch)
        raise


def launch_into(orch, handle, binding, config, *, dependencies=(), permit=None):
    binding.validate(permit=permit)
    tasks = [host_binding.invocation_args(args, dependencies) for args in binding.task_args]
    writes = storage.begin_writes(binding.batch.worker, binding.fixed_writes, permit=permit)
    result = orch.submit_next_level_group(handle, tasks, config, workers=list(range(4)))
    storage.written(permit, writes)
    return result


def launch(worker, handle, binding, config):
    binding.validate()

    def root(orch, _args, _config):
        launch_into(orch, handle, binding, config)

    return binding.batch.launch(worker, root)
