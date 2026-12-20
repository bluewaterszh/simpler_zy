# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compose independent Indexer projections and supply local scan inputs."""

import hashlib
from dataclasses import dataclass, field
from threading import Lock
from weakref import WeakSet

import numpy as np
from simpler.callable_identity import CallableHandle
from simpler.task_interface import CallConfig, TaskHandle
from simpler.worker import RunHandle

from tests.st.wse.host_build_graph.dsv41.common import host_binding
from tests.st.wse.host_build_graph.dsv41.common.deployment import core_lists, require_die
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.k.kernels.orchestration.deploy import (
    placement_rows as k_placement_rows,
)
from tests.st.wse.host_build_graph.dsv41.operators.k.kernels.orchestration.latent_binding import validate_latent_source
from tests.st.wse.host_build_graph.dsv41.operators.k.program import plan as plan_k
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration.deploy import (
    GUARD,
)
from tests.st.wse.host_build_graph.dsv41.operators.q.kernels.orchestration.qa_norm_input import (
    validate_source as validate_qr,
)
from tests.st.wse.host_build_graph.dsv41.operators.q.program import plan as plan_q
from tests.st.wse.host_build_graph.dsv41.operators.weights.kernels.orchestration.deploy import OWNER as WEIGHT_OWNER
from tests.st.wse.host_build_graph.dsv41.operators.weights.kernels.orchestration.deploy import mapping as weight_mapping
from tests.st.wse.host_build_graph.dsv41.operators.weights.kernels.orchestration.upstream_input import (
    validate_source as validate_norm,
)
from tests.st.wse.host_build_graph.dsv41.operators.weights.program import plan as plan_weights

from . import fixed_global_regions as storage
from .exchange import native as exchange
from .frontend_plan import default_plan
from .peer_binding import Region, initialize_all
from .topology import CORES, LI_GROUPS

QW_IDS = dict(q=130, weights=131, gather=120)
KERNEL_IDS = dict(QW_IDS, k=132)
HADAMARD_SCALE = np.float32(1 / np.sqrt(128))


def bf16(values):
    values = np.asarray(values)
    if values.dtype == np.uint16:
        return np.ascontiguousarray(values, dtype="<u2")
    bits = np.asarray(values, dtype="<f4").view("<u4")
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype("<u2")


def hadamard(options):
    if "li_hadamard_transpose" in options:
        ht = np.asarray(options["li_hadamard_transpose"])
        if ht.shape != (128, 128) or ht.dtype != np.uint16:
            raise ValueError("li_hadamard_transpose requires BF16 uint16 [128,128]")
        return bf16(ht)
    h = np.ones((1, 1), np.float32)
    while len(h) < 128:
        h = np.block([[h, h], [h, -h]])
    return bf16(h.T)


def index_quant_mode(options):
    """2: direct post-RoPE MXFP4. 0: explicit normalized-Hadamard experiment."""
    return 0 if "li_hadamard_transpose" in options or options.get("index_transform") == "hadamard" else 2


def index_transform_operand(options):
    return hadamard(options) if index_quant_mode(options) == 0 else np.zeros((128, 128), "<u2")


def index_cache_basis(options):
    """Version the on-device representation, independently of page placement."""
    if index_quant_mode(options) == 2:
        return "rope-mxfp4-rne-v1"
    return "normalized-hadamard-fp4-v1:" + hashlib.sha256(hadamard(options).tobytes()).hexdigest()


def require_index_cache_basis(basis, options):
    if basis != index_cache_basis(options):
        raise ValueError("index K history must be rebuilt with the same quantization basis as Indexer Q")


def linked_inputs(inputs, front, options):
    return dict(inputs, qr_source=front["qr_source"], weight_source=front["weight_source"], options=options)


def projection_fields(inputs):
    """Encode the immutable Q weights, packed angles and quantization profile."""
    cos_sin = np.asarray(inputs["cs"], dtype="<f4").reshape(8, 32, 2)
    sine = np.zeros((64, 64), "<f4")
    cosine = np.zeros_like(sine)
    sine[:8] = np.repeat(cos_sin[:, :, 1], 2, axis=1)
    cosine[:8] = np.repeat(cos_sin[:, :, 0], 2, axis=1)
    options = inputs.get("options", {})
    mode = index_quant_mode(options)
    sine[8, 0] = HADAMARD_SCALE if mode == 0 else 1
    weights, scales = zip(*inputs["qweights"], strict=True)
    if len(weights) != 32 or any(
        np.asarray(v).shape != shape or np.asarray(v).dtype != np.uint8
        for group, shape in ((weights, (128, 1280)), (scales, (128, 40)))
        for v in group
    ):
        raise ValueError("Indexer Q needs 32 heads of K1280 B-major code and scale panels")
    return dict(
        quant_mode=mode,
        weight_payload=np.concatenate(weights),
        weight_scales=np.concatenate(scales),
        sine=sine,
        cosine=cosine,
        hadamard_transpose=index_transform_operand(options),
    )


def weight_shards(ww):
    w = bf16(ww)
    if w.shape != (32, 5120):
        raise ValueError("Indexer weights require [32,5120]")
    return [dict(w=w[:, k : k + 64].T) for k in range(0, 5120, 64)]


def make_qw_inputs(inputs, cores):
    """Adapt the eight-token Q/W model operands or the standalone logical fixture."""
    chained = "qr_source" in inputs
    if chained != ("weight_source" in inputs):
        raise ValueError("chained Q/W requires both QR and normalized-X bindings")
    plan = default_plan(qr_cores=tuple(range(80)) if chained else None, li_receivers=LI_GROUPS)
    phase_bytes = max(max(e.source_bytes, e.destination_bytes) for e in plan.exchanges())
    stride = ((max(phase_bytes, 64 * (1280 + 40), 8 * 64 * 128 * 2) + 128 + 511) // 512) * 512
    source = np.full((cores, 4 * stride), GUARD, np.uint8)
    source[:, stride + 64 : stride + 64 + 8 * 4096 * 2] = 0
    if not chained:
        qr, scales = (np.asarray(inputs[n]) for n in ("qr", "qs"))
        if qr.shape != (8, 1280) or scales.shape != (8, 40) or qr.dtype != np.uint8 or scales.dtype != np.uint8:
            raise ValueError("standalone Q/W requires prequantized QR [8,1280] and scales [8,40]")
        for task in plan.qr_tasks:
            b, e = task.channels
            for r in range(*task.rows):
                start = 64 + r * 1280 + b
                source[task.core, start : start + e - b] = qr[r, b:e]
                start = 64 + 8 * 1280 + r * 40 + b // 32
                source[task.core, start : start + (e - b) // 32] = scales[r, b // 32 : e // 32]
    q = dict(plan=plan, mode=1, phase_stride=stride, sources=source, **projection_fields(inputs))
    if chained:
        q["qr_source"] = inputs["qr_source"]
    x = np.zeros((8, 5120), "<u2") if chained else bf16(inputs["x"])
    shards = [dict(data, x=x[:, 64 * i : 64 * (i + 1)]) for i, data in enumerate(weight_shards(inputs["ww"]))]
    return dict(q_inputs=q, weight_inputs=shards, weight_source=inputs.get("weight_source"))


def q_arguments(inputs, ids=QW_IDS):
    return dict(
        inputs["q_inputs"],
        kernel_id=ids["q"],
        gather_kernel_id=ids["gather"],
        auxiliary_routes=False,
    )


def weight_arguments(inputs, ids=QW_IDS, *, scope_owners):
    members = tuple(inputs.get("weight_members", scope_owners[:80]))
    if len(members) != 80 or not set(members) <= set(scope_owners):
        raise ValueError("weights require 80 members")
    result = dict(
        fixtures=inputs["weight_inputs"],
        mode="projection_pipeline",
        kernel_id=ids["weights"],
        # W places ordered logical participants across all four Devices.
        weight_members=tuple(scope_owners.index(owner) for owner in members),
        weight_owner=scope_owners.index(inputs.get("weight_owner", members[WEIGHT_OWNER])),
        input_source=inputs.get("weight_source"),
        gather_kernel_id=ids["gather"],
    )
    if "weight_members" not in inputs:
        del result["weight_members"]
    return result


SCAN_RECORD_BYTES = 2176


DEFAULT_OFFSETS = dict(q=0x200000, weights=0x800000, k=0xC00000, scan=0xE00000)


def _aligned(value):
    return (value + 63) // 64 * 64


def _wait_sources(qr_source, weight_source, k_source):
    completions = []
    if qr_source is not None:
        completions.append(qr_source.get("ready_after_task"))
    if weight_source is not None:
        completions.append(weight_source.get("completion", weight_source.get("producer_stage")))
    if k_source is not None:
        records = k_source.get("row_records")
        if records is None:
            completions.append(k_source.get("ready_after_task"))
        else:
            completions.extend(record.get("ready_after_task") for record in records)
    waited = []
    for completion in completions:
        if isinstance(completion, RunHandle):
            if not any(completion is previous for previous in waited):
                completion.wait()
                waited.append(completion)
        elif not isinstance(completion, TaskHandle) and not (type(completion) is int and completion >= 0):
            raise TypeError("resident LI inputs require a RunHandle, TaskHandle or diagnostic producer stage")


def _k_fields(inputs):
    from tests.st.wse.host_build_graph.dsv41.operators.k.kernels.orchestration.deploy import (  # noqa: PLC0415
        pipeline_field_sizes,
    )

    members = tuple(inputs.get("k_members", range(8)))
    owner = inputs.get("k_owner", members[0])
    result = {}
    for rank, member in enumerate(members):
        cursor = 0
        fields = []
        for name, size in pipeline_field_sizes(inputs, member=member, owner=owner, rows=len(inputs["x"])):
            fields.append((name, cursor, size))
            cursor += _aligned(size)
        result[rank] = tuple(fields)
    return result


def _preflight(memories, devices, q_binding, w_binding, k_inputs, offsets, live, k_cores):
    writes = []
    ledger = []

    def record(stage, owner, name, ep, *, write=True):
        if write:
            writes.append((f"{stage}.{owner}.{name}", ep))
        window = memories[ep.child].get_base_addr(coreid=ep.core)
        ledger.append(
            dict(
                stage=stage,
                owner=owner,
                field=name,
                child=ep.child,
                core=ep.core,
                device_id=ep.device_id,
                offset=ep.address.base - window.base,
                bytes=ep.nbytes,
            )
        )

    for rank, endpoint in enumerate(q_binding.arenas):
        record("q", rank, "arena", endpoint)
    for (rank, name), endpoint in q_binding.fields.items():
        record("q", rank, name, endpoint, write=False)
    for rank, endpoint in enumerate(w_binding.allocations):
        record("weights", rank, "arena", endpoint)
    if k_inputs is not None:
        members = tuple(k_inputs.get("k_members", range(8)))
        for rank, fields in _k_fields(k_inputs).items():
            core = k_cores[0][rank]
            address = memories[0].get_base_addr(coreid=core) + offsets["k"]
            for name, relative, size in fields:
                record("k", members[rank], name, Endpoint(address + relative, size, 0, core, devices[0]))
    host_binding.validate(memories, devices, live=live, writes=writes)
    for i, (left_name, left) in enumerate(writes):
        for right_name, right in writes[i + 1 :]:
            if (left.child, left.core) != (right.child, right.core):
                continue
            if max(left.address.base, right.address.base) < min(
                left.address.base + left.nbytes, right.address.base + right.nbytes
            ):
                raise ValueError(f"LI writable fields overlap: {left_name} and {right_name}")
    return tuple(ledger)


def _task_dependencies(values, name):
    values = tuple(values)
    if any(not isinstance(value, TaskHandle) for value in values):
        raise TypeError(name + " must contain actual native TaskHandles")
    return values


@dataclass(eq=False)
class Registrations:
    worker: object
    q: dict
    gathers: dict
    weights: object
    weight_transfers: object
    k: dict
    k_delivery: dict
    k_writeback: dict
    owner: object = field(repr=False)
    owned: list = field(default_factory=list)
    retired: bool = False
    scan_delivery: dict = field(default_factory=dict)
    scan_consumer: object = None
    delivery_plan: object = None
    consumer_plan: object = None

    def __post_init__(self):
        self._holder = self.owner
        self._worker = self.worker
        self._lock = Lock()
        self._busy = False
        self._attempt = 0
        self._run = None
        self._calls = None
        self._orch = None
        self._entered = False
        self._owned = tuple(self.owned)
        self._extra = (self.delivery_plan, self.consumer_plan)
        self._issued = self._tokens()
        if len(self._issued) != len(self._owned) or any(
            data[0] is not handle for data, handle in zip(self._issued.values(), self._owned, strict=True)
        ):
            raise ValueError("Indexer registration does not own the issued tokens in order")

    def _tokens(self):
        result = {}
        expected_roles = self._holder.registration_counts()
        expected_roles.update(
            scan_delivery=set() if self.delivery_plan is None else self.delivery_plan.counts,
            scan_consumer=None if self.consumer_plan is None else {None},
        )
        for role, expected in expected_roles.items():
            current = getattr(self, role)
            if expected is None:
                if current is not None:
                    raise ValueError(f"unexpected Indexer registration {role}")
                continue
            if role in ("weights", "scan_consumer"):
                entries = ((None, current),)
            else:
                if (
                    not isinstance(current, dict)
                    or any(type(k) is not int for k in current)
                    or set(current) != expected
                ):
                    raise ValueError(f"Indexer registration {role} requires counts {sorted(expected)}")
                entries = sorted(current.items())
            for count, handle in entries:
                if not isinstance(handle, CallableHandle) or handle.kind != "CHIP_CALLABLE":
                    raise ValueError(f"invalid Indexer registration {role}[{count}]")
                result[role, count] = (handle, handle.digest, handle.hashid, handle.kind, handle.target_namespace)
        return result

    def check(self, binding):
        if (
            self.retired
            or self not in binding._leases
            or self.worker is not self._worker
            or binding.worker is not self.worker
            or self.owner is not binding
            or binding is not self._holder
        ):
            raise ValueError("LI needs a live registration lease owned by the same Worker")
        if self.delivery_plan is not self._extra[0] or self.consumer_plan is not self._extra[1]:
            raise ValueError("Indexer scan registration plan changed")
        entries = self._tokens()
        if entries.keys() != self._issued.keys():
            raise ValueError("Indexer registration roles changed")
        for (role, count), token in entries.items():
            original = self._issued[role, count]
            if token[0] is not original[0] or token[1:] != original[1:]:
                raise ValueError(f"changed Indexer registration {role}[{count}]")
        if len(self.owned) != len(self._owned) or any(a is not b for a, b in zip(self.owned, self._owned, strict=True)):
            raise ValueError("Indexer registration ownership changed")

    @property
    def ledger(self):
        return tuple(dict(role=role, count=count, handle=repr(data[0])) for (role, count), data in self._issued.items())

    def _enter(self, orch):
        with self._lock:
            if not self._busy or self._orch is not orch or self._entered:
                raise ValueError("Indexer launch requires its current issuing graph exactly once")
            self._entered = True

    def _issue(self, submit, graph, calls):
        # Worker.submit builds the graph synchronously and only then returns this graph's RunHandle.
        with self._lock:
            self.check(self._holder)
            if self._busy or (self._attempt and (self._run is None or not self._run[1].finalized)):
                raise RuntimeError("previous Indexer invocation has not retired")
            self._busy = True
            self._attempt += 1
            attempt = self._attempt
            previous = None if self._run is None else self._run[1]
            self._run = None
            self._entered = False
            self._delivered = False
            self._calls = calls

        def invoke(orch, args, config):
            self._holder.validate(self)
            self._orch = orch
            try:
                result = graph(orch, args, config)
                if not self._delivered:
                    raise ValueError("Indexer graph omitted its issued projection")
                return result
            finally:
                self._orch = None

        try:
            if previous is not None:
                previous.wait()
            run = submit(invoke)
            if not isinstance(run, RunHandle) or not self._delivered or run is previous:
                raise ValueError("Indexer submission did not return its actual RunHandle")
            with self._lock:
                self._run = (attempt, run)
            return run
        finally:
            with self._lock:
                self._busy = False

    def retire(self, completion, *, calls=None):
        """Only the most recent submission of this exact lease can authorize release."""
        with self._lock:
            if self.retired:
                raise RuntimeError("LI registration lease is already retired")
            self.check(self._holder)
            if not isinstance(completion, RunHandle):
                raise TypeError("LI retirement requires the real Worker RunHandle")
            if (
                self._busy
                or self._run is None
                or self._run[0] != self._attempt
                or self._run[1] is not completion
                or self._calls is not calls
                or (calls is not None and not any(completion is run for run in calls.completed))
            ):
                raise ValueError("Indexer retirement requires the latest issued RunHandle")
            self._busy = True
        try:
            completion.wait()
            with self._lock:
                self.check(self._holder)
                self.retired = True
                self._holder._leases.discard(self)
            if calls is None:
                host_binding.retire_registrations(self.worker, reversed(self._owned))
            else:
                calls.retire(*reversed(self._owned))
        finally:
            with self._lock:
                self._busy = False


@dataclass
class Binding:
    worker: object
    q_binding: object
    weight_binding: object
    k_binding: object
    owners: tuple
    kernel_ids: dict
    offsets: dict
    next_global_offset: int
    frames: tuple
    source_endpoints: tuple
    q: dict
    q_receivers: tuple
    weight: Endpoint
    weight_rank: int
    built: object = field(repr=False)
    stages: tuple = field(init=False, repr=False)

    def __post_init__(self):
        self.stages = self.q_binding, self.weight_binding, self.k_binding
        self._programs = (self.built, self.built.q, self.built.weights, self.built.k, self.built.exchange)
        self._leases = WeakSet()
        self._signature = self._operands()

    def _operands(self):
        return (
            self.worker,
            self.owners,
            tuple(self.kernel_ids.items()),
            tuple(self.offsets.items()),
            self.source_endpoints,
            tuple(self.q["records"].items()),
            self.q["queries"],
            self.q_receivers,
            self.weight,
            self.weight_rank,
            self.next_global_offset,
        )

    def registration_counts(self):
        key = self.k_binding
        transfer = self.weight_binding.transfers
        return dict(
            q=set(self.q_binding.counts),
            gathers=set().union(*(plan.counts for plan in self.q_binding.gathers)),
            weights={None},
            weight_transfers=None if transfer is None else transfer.counts,
            k=set() if key is None else {len(key.members)},
            k_delivery=set() if key is None or key.delivery is None else key.delivery.counts,
            k_writeback=set() if key is None or key.writeback is None else key.writeback.counts,
        )

    @property
    def images(self):
        return tuple(image for stage in self.stages if stage is not None for image in stage.images)

    def validate(self, registration):
        if not isinstance(registration, Registrations) or self._operands() != self._signature:
            raise ValueError("changed Indexer binding or registration")
        registration.check(self)
        for plan in registration._extra:
            if plan is not None:
                plan.validate()
        current = self.q_binding, self.weight_binding, self.k_binding
        for stage, expected in zip(current, self.stages, strict=True):
            if stage is not expected:
                raise ValueError("Indexer changed a prepared stage")
            if stage is not None:
                stage.validate()

    def submit(self, registration, graph, *, readers=(), batch=None, calls=None):
        self.validate(registration)
        callback = self.k_binding.completed if self.k_binding is not None else None
        if registration.consumer_plan is not None and batch is not registration.consumer_plan.batch:
            raise ValueError("Indexer scan requires its own prepared batch")
        if batch is not None:
            if batch.worker is not self.worker or calls is not None or callback is not None:
                raise ValueError("Indexer batch must own this Worker and its sole completion callback")

            def submit(invoke):
                return batch.launch(self.worker, invoke)
        elif calls is not None:
            if calls.worker is not self.worker:
                raise ValueError("Indexer layer calls belong to another Worker")

            def submit(invoke):
                return calls.submit(invoke, readers=(*self.images, *readers), callback=callback)
        else:

            def submit(invoke):
                return storage.submit(self.worker, invoke, readers=(*self.images, *readers), callback=callback)

        return registration._issue(submit, graph, calls)

    @property
    def placement(self):
        return dict(
            q=self.q_binding.placement,
            weights=self.weight_binding.placement,
            k=self.k_binding.placement if self.k_binding is not None else (),
        )

    def register(
        self, built, *, build_dir, pto_isa_root=None, delivery_plan=None, consumer_plan=None, consumer_program=None
    ):
        programs = (built, built.q, built.weights, built.k, built.exchange)
        if any(actual is not expected for actual, expected in zip(programs, self._programs, strict=True)):
            raise ValueError("Indexer registration requires the original build")
        if (consumer_plan is None) != (consumer_program is None) or (
            consumer_plan is not None and delivery_plan is None
        ):
            raise ValueError("Indexer scan registration requires its complete delivery and consumer")
        if delivery_plan is not None and delivery_plan.worker is not self.worker:
            raise ValueError("Indexer delivery belongs to another Worker")
        if consumer_plan is not None and consumer_plan.batch.worker is not self.worker:
            raise ValueError("Indexer consumer belongs to another Worker")
        owned = []
        with host_binding.registering(self.worker, owned=owned) as keep:
            q_handles = keep(built.q.register(self.worker, self.q_binding.counts, kernel_id=self.kernel_ids["q"]))
            counts = set().union(*(plan.counts for plan in self.q_binding.gathers))
            gathers = keep(built.exchange.register(self.worker, counts, kernel_id=self.kernel_ids["gather"]))
            weight_handle = keep(built.weights.register(self.worker, kernel_id=self.kernel_ids["weights"]))
            weight_transfers = self.weight_binding.register_transport()
            if weight_transfers is not None:
                keep(weight_transfers)
            k_handles, delivery, writeback = {}, {}, {}
            if self.k_binding is not None:
                k_handles = keep(
                    built.k.register(self.worker, (len(self.k_binding.members),), kernel_id=self.kernel_ids["k"])
                )
                delivery, writeback = self.k_binding.register_transport(
                    self.worker, build_dir=build_dir, pto_isa_root=pto_isa_root
                )
                keep(delivery)
                keep(writeback)
            extra = {}
            if delivery_plan is not None:
                extra["scan_delivery"] = keep(
                    built.exchange.register(self.worker, delivery_plan.counts, kernel_id=delivery_plan.kernel_id)
                )
                if consumer_plan is not None:
                    extra["scan_consumer"] = keep(self.worker.register(consumer_program))
            lease = Registrations(
                self.worker,
                q_handles,
                gathers,
                weight_handle,
                weight_transfers,
                k_handles,
                delivery,
                writeback,
                self,
                owned,
                delivery_plan=delivery_plan,
                consumer_plan=consumer_plan,
                **extra,
            )
            self._leases.add(lease)
            return lease

    def launch_into(
        self,
        orch,
        registration,
        config=None,
        *,
        dependencies=(),
        qr_dependencies=(),
        weight_dependencies=(),
        k_dependencies=(),
    ):
        """Append Q, Weights and K with their own real producer dependencies."""
        self.validate(registration)
        config = config or CallConfig()
        dependencies = _task_dependencies(dependencies, "dependencies")
        qr_dependencies = _task_dependencies(qr_dependencies, "qr_dependencies")
        weight_dependencies = _task_dependencies(weight_dependencies, "weight_dependencies")
        k_dependencies = _task_dependencies(k_dependencies, "k_dependencies")
        if self.q_binding.deferred_input and not qr_dependencies:
            raise ValueError("diagnostic QR stage requires actual QR producer TaskHandles")
        if self.weight_binding.deferred_input and not weight_dependencies:
            raise ValueError("diagnostic weights stage requires actual norm producer TaskHandles")
        if self.k_binding is not None and self.k_binding.deferred_input and not k_dependencies:
            raise ValueError("diagnostic K stage requires actual latent producer TaskHandles")
        registration._enter(orch)
        ready = self.q_binding.launch(
            orch, registration.q, registration.gathers, config, dependencies=(*dependencies, *qr_dependencies)
        )
        ready = self.weight_binding.launch_into(
            orch,
            registration.weights,
            config,
            dependencies=ready,
            producer_dependencies=weight_dependencies,
            transfer_handles=registration.weight_transfers,
        )
        if self.k_binding is not None:
            ready = self.k_binding.launch(
                orch,
                registration.k,
                config,
                dependencies=(*ready, *k_dependencies),
                delivery_handles=registration.k_delivery,
                writeback_handles=registration.k_writeback,
            )
        if registration.delivery_plan is not None:
            ready = registration.delivery_plan.launch(orch, registration.scan_delivery, config, dependencies=ready)
        registration._delivered = True
        return ready


def prepare(  # noqa: PLR0912, PLR0913
    worker,
    inputs,
    *,
    built,
    offsets=None,
    global_offset=0x50000000,
    device_ids=(0, 1, 2, 3),
    resident_cores=None,
    scope_owners=None,
    q_placement=None,
    k_placement=None,
    build_dir=None,
    pto_isa_root=None,
):
    with_k = "k_inputs" in inputs
    if with_k and built.k is None:
        raise ValueError("Indexer K inputs need a pipeline build")
    roles = KERNEL_IDS if with_k else QW_IDS
    ids = roles | inputs.get("kernel_ids", {})
    if (
        set(ids) != set(roles)
        or len(set(ids.values())) != len(roles)
        or any(type(v) is not int or not 0 <= v <= 0xFFFFFFFF for v in ids.values())
    ):
        raise ValueError("Indexer kernel role IDs must be distinct nonnegative integers")
    q_inputs = q_arguments(inputs, ids)
    qr_source = q_inputs.get("qr_source")
    weight_source = inputs.get("weight_source")
    k_source = inputs.get("k_source")
    chained = qr_source is not None
    if chained != (weight_source is not None) or (with_k and chained) != (k_source is not None):
        raise ValueError("resident Indexer inputs require QR, normalized-X and any K latent source together")
    _wait_sources(qr_source, weight_source, k_source)
    owners = len(q_inputs["sources"]) if resident_cores is None else resident_cores
    if type(owners) is not int or not 80 <= owners <= 120 or owners % 4:
        raise ValueError("Indexer requires 80..120 resident owners in the selected four-Device model")
    scope_owners = tuple(range(owners)) if scope_owners is None else tuple(scope_owners)
    if (
        len(scope_owners) != owners
        or any(type(owner) is not int for owner in scope_owners)
        or set(scope_owners) != set(range(owners))
        or len(q_inputs["sources"]) != owners
    ):
        raise ValueError("Indexer block owners must be a complete permutation of resident cores")
    q_inputs["scope_owners"] = scope_owners
    plan = q_inputs["plan"]
    plan.validate()
    if plan.heads != 32:
        raise ValueError("QLI requires 32 Q heads")
    offsets = DEFAULT_OFFSETS | ({} if offsets is None else dict(offsets))
    if set(offsets) != set(DEFAULT_OFFSETS) or any(
        type(value) is not int or value < 0 or value % 64 for value in offsets.values()
    ):
        raise ValueError("LI offsets must use aligned q/weights/k/scan keys")
    devices = tuple(device_ids)
    memories = tuple(require_die(worker, devices))
    live = []
    if chained:
        validated_qr = validate_qr(memories, qr_source, plan.query_count, members=scope_owners, device_ids=devices)
        validated_norm = validate_norm(worker, weight_source)
        validated_latent_rows = validate_latent_source(k_source, len(inputs["k_inputs"]["x"])) if with_k else ()
        live.extend((f"qr[{owner}]", endpoint) for owner, endpoint in validated_qr["allocations"])
        live.extend((f"norm[{rank}]", shard["endpoint"]) for rank, shard in enumerate(validated_norm["shards"]))
        live.extend((f"latent[{row}]", record["endpoint"]) for row, record in enumerate(validated_latent_rows))
    q_inputs["resident_cores"] = owners
    weight_inputs = weight_arguments(inputs, ids, scope_owners=scope_owners)
    weight_inputs["resident_cores"] = owners
    k_inputs = None
    if with_k:
        k_inputs = dict(inputs["k_inputs"], resident_cores=owners, kernel_id=ids["k"], gather_kernel_id=ids["gather"])
        for name in ("k_members", "k_owner"):
            if name in inputs:
                k_inputs[name] = inputs[name]
        if chained:
            k_inputs["latent_source"] = k_source
        for name, value in (k_inputs.get("index_cache") or {}).items():
            if isinstance(value, dict):
                live.extend(
                    (f"index_cache.{name}[{owner}]", endpoint) for owner, endpoint in value.get("endpoints", {}).items()
                )
        k_members = tuple(k_inputs.get("k_members", range(8)))
        if (
            len(k_members) != 8
            or len(set(k_members)) != 8
            or any(type(owner) is not int or not 0 <= owner < owners for owner in k_members)
            or k_inputs.get("k_owner", k_members[0]) not in k_members
        ):
            raise ValueError("K requires eight distinct resident ordered members and its member owner")
    members, _ = weight_mapping(weight_inputs)
    if any(owner >= owners for owner in members):
        raise ValueError("weight member outside LI resident scope")
    if any(sum(owner % 4 == child for owner in members) != 20 for child in range(4)):
        raise ValueError("source weights membership requires twenty owners on each Device")
    q_cores = None if q_placement is None else core_lists(q_placement, owners // 4)
    k_cores = k_placement_rows(k_inputs, placement=k_placement) if with_k else core_lists(k_placement, (0, 0, 0, 0))
    q_binding = plan_q(
        worker,
        q_inputs,
        placement=q_cores,
        memories=memories,
        device_ids=devices,
        global_offset=global_offset,
        arena_offset=offsets["q"],
    )
    weight_binding = plan_weights(
        worker,
        weight_inputs,
        device_ids=devices,
        global_offset=q_binding.next_global_offset,
        arena_offset=offsets["weights"],
        placement=None,
        build_dir=build_dir,
        pto_isa_root=pto_isa_root,
    )
    frames = _preflight(memories, devices, q_binding, weight_binding, k_inputs, offsets, live, k_cores)
    cursor = weight_binding.next_global_offset
    k_binding = None
    if with_k:
        protected = [endpoint for _name, endpoint in live]
        protected.extend(q_binding.arenas)
        protected.extend(weight_binding.allocations)
        k_binding = plan_k(
            worker,
            k_inputs,
            memories=memories,
            device_ids=devices,
            global_offset=cursor,
            workspace_offset=offsets["k"],
            live_endpoints=protected,
            placement=k_cores,
        )
        cursor = k_binding.next_global_offset
    query_endpoints = tuple(
        q_binding.fields[receivers[0], "records"].slice(64 + query * plan.heads * 68, plan.heads * 68)
        for query, receivers in enumerate(plan.li_receivers)
    )
    bound = Binding(
        worker,
        q_binding,
        weight_binding,
        k_binding,
        scope_owners,
        ids,
        offsets,
        cursor,
        frames,
        tuple(live),
        dict(
            records={rank: q_binding.fields[rank, "records"] for rank in range(owners)},
            queries=query_endpoints,
            **{f"query_{row}": endpoint for row, endpoint in enumerate(query_endpoints)},
        ),
        tuple(plan.li_receivers),
        weight_binding.weight,
        weight_binding.owner,
        built,
    )
    stages = [q_binding.uploads, weight_binding.uploads]
    if k_binding is not None:
        stages.append(k_binding.uploads)
    initialize_all(stages)
    return bound


def _owners(groups):
    tokens = {owner: (token, stripe) for token, group in enumerate(groups) for stripe, owner in enumerate(group)}
    if (
        len(groups) != 8
        or any(not group for group in groups)
        or set(tokens) != set(range(CORES))
        or sum(map(len, groups)) != CORES
    ):
        raise ValueError("scan groups must partition 120 owners into eight nonempty token groups")
    return tuple(tokens[owner] for owner in range(CORES))


def local_scan_q(records, groups=LI_GROUPS):
    """Expose the one live token row on every logical owner without moving payloads."""
    return tuple(records[key] for key in _owners(groups))


def local_scan_weights(weights, groups=LI_GROUPS):
    return tuple(weights[key] for key in _owners(groups))


def prepare_scan(
    worker,
    projection,
    memories,
    *,
    device_ids,
    global_offset,
    scan_offset=39 * 1024**2,
    groups=LI_GROUPS,
    q_receivers=None,
):
    """Gather one BF16 row per owner, including only missing L20 Q records."""
    groups = tuple(map(tuple, groups))
    if projection.worker is not worker or len(projection.owners) != CORES or projection.weight.nbytes != 512:
        raise ValueError("scan requires resident Q and one BF16 [8,32] weight producer")
    if q_receivers is None:
        q_receivers = groups
    if tuple(map(tuple, q_receivers)) != projection.q_receivers or len(q_receivers) != 8:
        raise ValueError("scan Q receivers must match the Q projection")
    source = projection.weight

    # Segment coordinates are relative to the actual SRAM window of each physical member.
    def offset(endpoint):
        return endpoint.address.base - memories[endpoint.child].get_base_addr(coreid=endpoint.core).base

    member = projection.weight_rank
    regions = [Region(member, offset(source), source)]
    supplied = set()
    queries, weights, receivers = {}, {}, []
    live = [("weight", source), *projection.source_endpoints]
    writes = []
    for owner, (token, stripe) in enumerate(_owners(groups)):
        child, core, _ = projection.q_binding.placement[owner]
        record = projection.q["records"][owner]
        if (record.child, record.core, record.device_id) != (child, core, device_ids[child]):
            raise ValueError("scan Q must be local to its placed scan owner")
        query = record.slice(64 + token * SCAN_RECORD_BYTES, SCAN_RECORD_BYTES)
        window = memories[child].get_base_addr(coreid=core)
        local = (child, core) == (source.child, source.core)
        weight = (
            source.slice(token * 64, 64)
            if local
            else Endpoint(window + scan_offset, 64, child, core, device_ids[child])
        )
        queries[token, stripe] = query
        weights[token, stripe] = weight
        live.append((f"query[{owner}]", query))
        if not local:
            writes.append((f"weight[{owner}]", weight))
        destination = weight
        spans = []
        if owner not in q_receivers[token]:
            root = q_receivers[token][0]
            row = projection.q["queries"][token]
            if token not in supplied:
                regions.append(Region(root, offset(row), row))
                supplied.add(token)
            target = query
            # One segment list can write two disjoint intervals. The gap has no segment.
            start = offset(target) if local else min(offset(target), scan_offset)
            stop = offset(target) + target.nbytes if local else max(offset(target) + target.nbytes, scan_offset + 64)
            destination = Endpoint(window + start, stop - start, child, core, device_ids[child])
            spans.append((root, offset(row), offset(target) - start, SCAN_RECORD_BYTES))
        if not local:
            spans.append((member, offset(source) + token * 64, scan_offset - offset(destination), 64))
        receivers.append((owner, record, destination, tuple(spans)))
    host_binding.validate(memories, device_ids, live=live, writes=writes)
    plan = exchange.prepare_regions(
        worker,
        regions,
        receivers,
        memories,
        members=CORES,
        device_ids=device_ids,
        global_offset=global_offset,
        kernel_id=projection.kernel_ids["gather"],
    )
    return dict(scan_q=queries, scan_weights=weights, query_rows=1), plan


def scan_inputs(binding, projection, *, built, name="scan_inputs", q_receivers=None):
    """Deliver scan inputs after the actual projected outputs are ready."""
    binding.completion.wait()
    memories = require_die(binding.worker, binding.device_ids)
    scan, plan = prepare_scan(
        binding.worker,
        projection,
        memories,
        device_ids=binding.device_ids,
        global_offset=binding.next_global_offset,
        scan_offset=binding.offset("scan", 39 * 1024**2),
        q_receivers=q_receivers,
    )
    handles = built.exchange.register(binding.worker, plan.counts, kernel_id=plan.kernel_id)
    config = binding.config_for(name)
    binding.calls.keep(*handles.values())
    plan.validate()
    binding.complete(
        binding.calls.submit(lambda orch, _args, _config: plan.launch(orch, handles, config), readers=plan.images),
        registrations=tuple(handles.values()),
    )
    binding.stages[name] = plan
    binding.next_global_offset = plan.next_global_offset
    return scan
