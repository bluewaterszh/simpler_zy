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
from ...common import tensor_transfer
from ...common.deployment import CORE_LIST_WORDS
from ...common.exchange import native as exchange
from ...common.host_binding import invocation_args, registering
from .kernels.orchestration import deploy
from .kernels.orchestration.deploy import index_key_arguments


class Binding(deploy.Binding):
    """Own submission and registration for the independent K program."""

    @property
    def images(self):
        if self.latent_image is not None:
            return self.uploads.image, self.latent_image
        return (self.uploads.image,)

    @property
    def completed(self):
        return None if self.writeback is None else self.writeback.completion()

    def submit(self, graph):
        self.validate()
        return storage.submit(self.worker, graph, readers=self.images, callback=self.completed)

    def launch(self, orch, handles, config, *, dependencies=(), delivery_handles=None, writeback_handles=None):
        self.validate()
        if self.latent_image is not None and not self.latent_image.readers:
            raise ValueError("K64 publication must be retained through the consuming Run")
        if self.writeback is not None and self.writeback.counts and writeback_handles is None:
            raise ValueError("foreign cache publication requires common writeback handles")
        if self.deferred_input and not dependencies:
            raise ValueError("K latent stage readiness requires actual producer TaskHandle dependencies")
        if len(self.members) not in handles:
            raise ValueError("missing K stage handle")
        if self.writeback is not None and not self.writeback.counts.issubset(writeback_handles or ()):
            raise ValueError("missing K writeback group handle")
        if self.delivery is not None and (
            delivery_handles is None or not self.delivery.counts.issubset(delivery_handles)
        ):
            raise ValueError("resident K input requires registered common transfer handles")
        storage.begin_writes(self.worker, self.writes)
        ready = (*dependencies, *self.input_dependencies)
        if self.delivery is not None:
            ready = self.delivery.launch(orch, delivery_handles, config, dependencies=ready)
        args = invocation_args(self.arguments, ready)
        completed = (orch.submit_next_level(handles[len(self.members)], args, config, worker=0),)
        if self.writeback is not None:
            return self.writeback.launch(orch, writeback_handles or {}, config, dependencies=completed)
        return completed

    def register_transport(self, worker, *, build_dir, pto_isa_root=None):
        """Compile/register required common transport before the Worker becomes busy."""
        if worker is not self.worker:
            raise ValueError("K transports must register with the prepared Worker")
        if self.latent_image is not None:
            self.latent_image.require(worker, 1)
        build_dir = Path(build_dir)
        with registering(worker) as keep:
            delivery = {}
            writeback = {}
            if self.delivery is not None:
                delivery = keep(
                    exchange.build(build_dir=build_dir / "delivery", pto_isa_root=pto_isa_root).register(
                        worker, self.delivery.counts, kernel_id=self.delivery.kernel_id
                    )
                )
            if self.writeback is not None and self.writeback.counts:
                writeback = keep(
                    tensor_transfer.build(build_dir=build_dir / "writeback", pto_isa_root=pto_isa_root).register(
                        worker, self.writeback.counts
                    )
                )
        return delivery, writeback


def plan(worker, inputs, *, memories, device_ids, global_offset, workspace_offset, live_endpoints, placement):
    """Queue this stage in the caller's transaction with a shared upload preflight."""
    return deploy.prepare(
        worker,
        inputs,
        memories=memories,
        device_ids=device_ids,
        global_offset=global_offset,
        workspace_offset=workspace_offset,
        live_endpoints=live_endpoints,
        placement=placement,
        binding_type=Binding,
    )


def prepare(
    worker,
    inputs,
    *,
    memories=None,
    device_ids=(0, 1, 2, 3),
    global_offset=0x60000000,
    workspace_offset=0x10000,
    live_endpoints=(),
    placement=None,
):
    bound = plan(
        worker,
        inputs,
        memories=memories,
        device_ids=device_ids,
        global_offset=global_offset,
        workspace_offset=workspace_offset,
        live_endpoints=live_endpoints,
        placement=placement,
    )
    bound.uploads.initialize()
    return bound


class Compiler(KernelCompiler):
    def __init__(self, platform, *, k_postprocess="single_pe_sram"):
        super().__init__(platform)
        if k_postprocess not in ("single_pe_sram", "four_pe"):
            raise ValueError("K postprocess must be single_pe_sram or four_pe")
        self.k_postprocess = k_postprocess

    def _sim_incore_compile_flags(self, core_type):
        return [
            *super()._sim_incore_compile_flags(core_type),
            "-ffp-contract=off",
            *(["-DDSV41_K_SINGLE_PE_SRAM"] if self.k_postprocess == "single_pe_sram" else []),
        ]


@dataclass
class Program:
    cores: tuple
    orchestration: bytes

    def register(self, worker, counts, *, kernel_id=4):
        with registering(worker) as keep:
            return {
                count: keep(
                    worker.register(
                        ChipCallable.build(
                            signature=SIGNATURE(count),
                            func_name="aicpu_orchestration_entry",
                            config_name="aicpu_orchestration_config",
                            binary=self.orchestration,
                            children=[(0, self.cores[0])] if count == 1 else [(kernel_id, self.cores[1])],
                        )
                    )
                )
                for count in sorted(set(counts))
            }


def _kernel(compiler, name, signature, build_dir, pto_isa_root):
    Path(build_dir).mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent / "kernels" / "incore" / name
    return CoreCallable.build(
        signature=signature,
        binary=compiler.compile_incore(
            str(source),
            core_type="",
            build_dir=str(build_dir),
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )


def children(platform="wsesim", *, build_dir, pto_isa_root=None, k_postprocess="single_pe_sram"):
    compiler = Compiler(platform, k_postprocess=k_postprocess)
    pipeline = _kernel(compiler, "pipeline.cpp", [D.INOUT, D.IN] + [D.SCALAR] * 10, build_dir, pto_isa_root)
    return [(132, pipeline)]


def build(platform="wsesim", *, build_dir, pto_isa_root=None, k_postprocess="single_pe_sram"):
    root = Path(__file__).parent / "kernels"
    compiler = Compiler(platform, k_postprocess=k_postprocess)
    post = _kernel(compiler, "kernel.cpp", [D.IN] * 5 + [D.INOUT] * 5 + [D.SCALAR], build_dir, pto_isa_root)
    kernels = children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root, k_postprocess=k_postprocess)
    return Program(
        (post, kernels[0][1]),
        compiler.compile_orchestration(
            "host_build_graph", str(root / "orchestration/orchestration.cpp"), build_dir=str(build_dir)
        ),
    )


def SIGNATURE(count):
    if count == 1:
        return [D.IN] * 5 + [D.INOUT] * 5 + [D.SCALAR] * (1 + CORE_LIST_WORDS)
    if count != 8:
        raise ValueError("K requires one postprocessing or eight projection Blocks")
    return [D.INOUT, D.IN] * count + [D.SCALAR] * (8 + CORE_LIST_WORDS)


__all__ = ["plan", "prepare", "build", "children", "index_key_arguments"]
