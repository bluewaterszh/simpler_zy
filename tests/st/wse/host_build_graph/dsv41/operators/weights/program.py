# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build the same rank-ordered weight projection for a root or a caller."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable, TaskHandle

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import fixed_global_regions as storage
from ...common import host_binding
from ...common.exchange import native as exchange
from .kernels.orchestration import deploy, layout

__all__ = ["Program", "build", "prepare"]


@dataclass
class Program:
    core: object
    orchestration: bytes

    def register(self, worker, *, kernel_id=0):
        return worker.register(
            ChipCallable.build(
                signature=[D.INOUT, D.IN] * layout.BLOCKS + [D.SCALAR] * layout.SCALARS,
                func_name="aicpu_orchestration_entry",
                config_name="aicpu_orchestration_config",
                binary=self.orchestration,
                children=[(kernel_id, self.core)],
            )
        )


def build_core(platform="wsesim", *, build_dir, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent / "kernels/incore/kernel.cpp"
    compiler = KernelCompiler(platform)
    return CoreCallable.build(
        signature=[D.INOUT, D.IN, D.SCALAR, D.SCALAR],
        binary=compiler.compile_incore(
            str(source),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    core = build_core(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    orch = KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    return Program(core, orch)


class Deployment(deploy.Prepared):
    def register_transport(self):
        if self.transfers is None:
            return None
        return self.transfer_program.register(self.worker, self.transfers.counts, kernel_id=self.transfers.kernel_id)

    def launch_into(
        self, orch, entry, config=None, *, dependencies=(), producer_dependencies=(), transfer_handles=None
    ):
        self.validate()
        deps = (*dependencies, *producer_dependencies, *self.input_dependencies)
        if any(not isinstance(t, TaskHandle) for t in deps):
            raise TypeError("weights dependencies must be actual native TaskHandles")
        if self.deferred_input and not producer_dependencies:
            raise ValueError("weights producer stage requires explicit producer TaskHandles")
        if self.transfers is not None and not self.transfers.counts.issubset(transfer_handles or {}):
            raise ValueError("weights resident input requires pre-registered common transport handles")
        config = config or CallConfig()
        storage.begin_writes(self.worker, self.writes)
        if self.transfers is not None:
            deps = self.transfers.launch(orch, transfer_handles, config, dependencies=deps)
        args = [host_binding.invocation_args(a, deps) for a in self.arguments]
        return (orch.submit_next_level_group(entry, args, config, workers=list(range(4))),)

    def launch(self, entry, *, config=None):
        self.validate()
        handles = self.register_transport()

        def release(_error):
            if handles:
                host_binding.retire_registrations(self.worker, reversed(tuple(handles.values())), cause=_error)

        return storage.submit(
            self.worker,
            lambda orch, _args, _config: self.launch_into(orch, entry, config, transfer_handles=handles),
            readers=self.images,
            callback=release,
        )


def plan(worker, inputs, *, device_ids, placement, global_offset, arena_offset, build_dir, pto_isa_root):
    prepared = deploy.prepare(
        worker,
        inputs,
        device_ids=device_ids,
        placement=placement,
        global_offset=global_offset,
        arena_offset=arena_offset,
        binding_type=Deployment,
    )
    if prepared.transfers is not None:
        prepared.transfer_program = exchange.build(build_dir=build_dir, pto_isa_root=pto_isa_root)
    return prepared


def prepare(
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    placement=None,
    global_offset=8 * 1024 * 1024,
    arena_offset=16 * 1024 * 1024,
    build_dir=None,
    pto_isa_root=None,
):
    prepared = plan(
        worker,
        inputs,
        device_ids=device_ids,
        placement=placement,
        global_offset=global_offset,
        arena_offset=arena_offset,
        build_dir=build_dir,
        pto_isa_root=pto_isa_root,
    )
    prepared.uploads.initialize()
    return prepared
