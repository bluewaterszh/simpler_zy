# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Native public compilation and registration interface."""

from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import ChipCallable, CoreCallable

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import fixed_global_regions as storage
from ...common.host_binding import invocation_args, registering
from .kernels.orchestration import deploy, layout


class Compiler(KernelCompiler):
    def _sim_incore_compile_flags(self, core_type):
        return [
            *super()._sim_incore_compile_flags(core_type),
            "-ffp-contract=off",
        ]


@dataclass
class Program:
    cores: tuple
    orchestration: bytes

    def register(self, worker, counts, *, kernel_id=0):
        with registering(worker) as keep:
            return {
                count: keep(
                    worker.register(
                        ChipCallable.build(
                            signature=SIGNATURE(count),
                            func_name="aicpu_orchestration_entry",
                            config_name="aicpu_orchestration_config",
                            binary=self.orchestration,
                            children=CHILDREN(self.cores, kernel_id),
                        )
                    )
                )
                for count in sorted(set(counts))
            }


def build_core(platform="wsesim", *, build_dir, pto_isa_root=None):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    root = Path(__file__).parent / "kernels"
    compiler = Compiler(platform)
    return CoreCallable.build(
        signature=[D.INOUT, D.IN, D.IN, D.SCALAR],
        binary=compiler.compile_incore(
            str(root / "incore/kernel.cpp"),
            core_type="",
            build_dir=str(build_dir),
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def build(platform="wsesim", *, build_dir, pto_isa_root=None):
    core = build_core(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)
    root = Path(__file__).parent / "kernels"
    compiler = Compiler(platform)
    return Program(
        (core,),
        compiler.compile_orchestration(
            "host_build_graph", str(root / "orchestration/orchestration.cpp"), build_dir=str(build_dir)
        ),
    )


def SIGNATURE(count):
    return [D.INOUT, D.IN, D.IN] * count + [D.SCALAR] * layout.SCALARS


def CHILDREN(cores, kernel_id=0):
    return [(kernel_id, cores[0])]


__all__ = ["prepare", "build"]


class Binding(deploy.Binding):
    def launch(self, orch, handles, gather_handles, config, *, dependencies=()):
        self.validate()
        if not set(self.counts).issubset(handles) or any(
            not plan.counts.issubset(gather_handles) for plan in self.gathers
        ):
            raise ValueError("missing Q or transport handle")
        if self.deferred_input and not dependencies:
            raise ValueError("QR declared producer stage requires actual TaskHandle dependencies")
        storage.begin_writes(self.worker, self.writes)
        ready = (*dependencies, *self.input_dependencies)
        if not self.arguments:
            for exchange in self.gathers:
                ready = exchange.launch(orch, gather_handles, config, dependencies=ready)
            return ready
        ready = self.gathers[0].launch(orch, gather_handles, config, dependencies=ready)
        for arguments, phases in zip(self.arguments, ((1,), (2, 3)), strict=True):
            invocations = [invocation_args(args, ready) for args in arguments]
            ready = (
                orch.submit_next_level_group(handles[self.counts[0]], invocations, config, workers=list(range(4))),
            )
            for phase in phases:
                if phase < len(self.gathers):
                    ready = self.gathers[phase].launch(orch, gather_handles, config, dependencies=ready)
        return ready


def plan(worker, inputs, **kwargs):
    return deploy.prepare(worker, inputs, binding_type=Binding, **kwargs)


def prepare(
    worker,
    inputs,
    *,
    memories=None,
    device_ids=(0, 1, 2, 3),
    global_offset=0x50000000,
    arena_offset=0x10000,
    placement=None,
):
    bound = plan(
        worker,
        inputs,
        memories=memories,
        device_ids=device_ids,
        global_offset=global_offset,
        arena_offset=arena_offset,
        placement=placement,
    )
    bound.uploads.initialize()
    return bound
