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
from simpler.task_interface import ChipCallable, CoreCallable, TaskArgs

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import fixed_global_regions as storage
from ...common import host_binding
from ...common.deployment import CORE_LIST_WORDS
from ...common.exchange.native import upload
from ..sparse_attn import program as attention
from ..sparse_attn.kernels.orchestration import reuse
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


def build_reindex(work_dir, *, pto_isa_root=None):
    """Compile the two dependent computations under the same grouped root."""
    work_dir = Path(work_dir)
    kernels = children(build_dir=work_dir / "scan", pto_isa_root=pto_isa_root)
    kernels += attention.children(build_dir=work_dir / "attention", pto_isa_root=pto_isa_root)
    return ChipCallable.build(
        signature=[
            *TENSOR_SIGNATURE,
            *attention.PAGED_SIGNATURE,
            *([D.SCALAR] * (CORE_LIST_WORDS + attention.PAGED_SCALARS)),
        ],
        func_name="reindex_attention",
        config_name="reindex_attention_config",
        binary=KernelCompiler("wsesim").compile_orchestration(
            "host_build_graph", str(HERE / "kernels/orchestration/orchestration.cpp"), build_dir=str(work_dir)
        ),
        children=kernels,
    )


def prepare_reindex(worker, inputs, *, device_ids=deployment.DEVICE_IDS, workspace_offset=0, global_offset=0):
    """Prepare a rescan and attention as one transaction including all page and pool reads."""
    devices = tuple(device_ids)
    plan = deployment.plan_scan(
        worker,
        inputs,
        mode=deployment.RetrievalMode.C1,
        device_ids=devices,
        workspace_offset=workspace_offset + (4 << 20),
    )
    if not plan.rescan:
        raise ValueError("reindex requires the ordered candidate lists")
    plan.preflight(global_offset, replacing=True)
    reuse.check_pages(worker, inputs, devices, writes=plan.writes)
    with host_binding.preparation(worker) as batch:
        scan = deployment.prepare(batch, plan, global_offset=global_offset)
        sparse = dict(
            inputs,
            query=inputs["q"],
            selection_scan=scan,
            selection_fa=scan.outputs["selection_fa"],
            global_offset=global_offset,
        )
        fa = attention.prepare(worker, sparse, device_ids=devices, batch=batch)
    try:
        attention.publish_pool(fa)
        for image, _ in scan.images:
            image.retire_with(batch)
    except BaseException:
        host_binding.rollback_batch(batch)
        raise
    return scan, fa


def launch_reindex(worker, handle, scan, fa, config):
    if scan.batch is not fa["batch"]:
        raise ValueError("reindex and attention require a single live binding")
    scan.validate()
    fa.validate()

    def root(orch, _args, _config):
        tasks = []
        for parts in zip(scan.task_args, fa.task_args_by_device, strict=True):
            args = TaskArgs()
            for part in parts:
                for i in range(part.tensor_count()):
                    args.add_tensor(part.tensor(i), part.tag(i), transfer=part.transfer(i))
            for part in parts:
                for i in range(part.scalar_count()):
                    args.add_scalar(part.scalar(i))
            tasks.append(args)
        storage.begin_writes(worker, scan.fixed_writes)
        return orch.submit_next_level_group(handle, tasks, config, workers=list(range(4)))

    return scan.batch.launch(worker, root)
