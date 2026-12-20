# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Build and submit the shared C2 program for standalone calls."""

import logging
from dataclasses import dataclass
from pathlib import Path

from simpler.task_interface import ArgDirection as D
from simpler.task_interface import CallConfig, ChipCallable, CoreCallable
from simpler.worker import RunReclamationUnconfirmed

from simpler_setup.kernel_compiler import KernelCompiler

from ...common import fixed_global_regions as storage
from ...common.peer_binding import retain_operands
from .kernels.orchestration import deploy

__all__ = ["build", "children", "prepare", "Program"]


@dataclass
class Program:
    core: object
    orchestration: bytes

    def register(self, worker):
        return worker.register(
            ChipCallable.build(
                signature=[D.INOUT, D.IN] * deploy.BLOCKS + [D.SCALAR] * deploy.DIRECT_SCALARS,
                func_name="aicpu_orchestration_entry",
                config_name="aicpu_orchestration_config",
                binary=self.orchestration,
                children=[(61, self.core)],
            )
        )


def children(platform="wsesim", *, build_dir, pto_isa_root=None):
    if build_dir is not None:
        Path(build_dir).mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent / "kernels/incore/kernel.cpp"
    compiler = KernelCompiler(platform)
    core = CoreCallable.build(
        signature=[D.INOUT, D.IN] + [D.SCALAR] * 8,
        binary=compiler.compile_incore(
            str(source),
            core_type="",
            build_dir=build_dir,
            pto_isa_root=pto_isa_root,
            extra_include_dirs=compiler.get_orchestration_include_dirs("host_build_graph"),
        ),
    )
    return [(61, core)]


def build(platform="wsesim", *, build_dir=None, pto_isa_root=None):
    core = children(platform, build_dir=build_dir, pto_isa_root=pto_isa_root)[0][1]
    source = Path(__file__).parent / "kernels/orchestration/orchestration.cpp"
    return Program(
        core, KernelCompiler(platform).compile_orchestration("host_build_graph", str(source), build_dir=build_dir)
    )


class Deployment(deploy.Binding):
    def launch(self, entry, *, config=None, consumers=(), calls=None):
        previous = self.metadata.get("completion")
        if previous is not None:
            previous.wait()
        for consumer in consumers:
            consumer.wait()
        self.validate()
        permit = self.metadata["permit"]
        image = self.metadata["generation"]
        revision = self.metadata["revision"]
        if image is not None:
            if self.cache["pool"]["generation"] is not image:
                raise ValueError("compressor pool publication changed after preparation")
            storage.preflight(self.worker, self.pool_updates, permit=permit, update=(image, revision))
        # One completed write advances each new output image from revision zero to one.
        outputs = {
            field: storage.Image(
                self.worker,
                (storage.region(field, self.fields[rank, field].address, 512) for rank in range(8)),
            )
            for field in ("latent", "state")
        }
        scratch = storage.stable_parts(self.writes, tuple(r for result in outputs.values() for r in result.regions))
        active = []
        config = config or CallConfig()

        def root(orch, _args, _config):
            if self.indirect:
                retain_operands(orch, self.indirect)
            storage.begin_writes(self.worker, scratch)
            for result in outputs.values():
                storage.begin_writes(self.worker, result.regions, update=(result, 0))
                active.append((result, 0))
            if image is not None:
                issued = storage.begin_writes(self.worker, self.pool_updates, permit=permit, update=(image, revision))
                active.append((image, revision))
            orch.submit_next_level_group(entry, list(self.arguments), config, workers=list(range(4)))
            if image is not None:
                storage.written(permit, issued)

        def completed(error):
            if isinstance(error, RunReclamationUnconfirmed):
                storage.quarantine(self.worker)
                return
            failure = error
            for current, version in reversed(active):
                try:
                    current.complete(self.worker, revision=version, error=failure)
                except BaseException as exc:
                    if current.pending:
                        storage.quarantine(self.worker)
                    if failure is None:
                        failure = exc
                    else:
                        logging.getLogger(__name__).exception("Secondary C2 retirement failure")
            if image is not None:
                self.metadata["revision"] = image.revision
            if error is None and failure is not None:
                raise failure

        readers = (self.uploads.image, *(p.generation for p in self.norm_publications))
        if calls is not None:
            run = calls.submit(root, callback=completed, readers=readers)
        else:
            run = storage.submit(self.worker, root, readers=readers, callback=completed)
        self.metadata["completion"] = run
        self._output_run = run, outputs
        return run


def prepare(
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    placement=None,
    members=None,
    global_offset=8 * 1024**2,
    arena_offset=16 * 1024**2,
    build_dir=None,
    pto_isa_root=None,
):
    """Keep the external operator's fixed workspace and the caller's existing memory cursor."""
    binding = deploy.prepare(
        worker,
        inputs,
        device_ids=device_ids,
        placement=placement,
        members=members,
        arena_offset=arena_offset,
        binding_type=Deployment,
    )
    generation = binding.cache["pool"]["generation"] if binding.cache is not None else None
    binding.metadata.update(
        permit=inputs.get("pool_write"),
        generation=generation,
        revision=generation.revision if generation is not None else 0,
        next_global_offset=global_offset,
    )
    binding.uploads.initialize()
    return binding
