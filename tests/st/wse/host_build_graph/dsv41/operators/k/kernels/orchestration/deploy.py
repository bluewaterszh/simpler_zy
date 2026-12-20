# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original K slicing, ordered local SUM, resident input delivery and cache publication."""

import struct
from dataclasses import dataclass, field

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TaskHandle, TensorArgType
from simpler.worker import RunHandle
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as storage
from tests.st.wse.host_build_graph.dsv41.common import tensor_transfer
from tests.st.wse.host_build_graph.dsv41.common.c1_cache import index_generation
from tests.st.wse.host_build_graph.dsv41.common.deployment import (
    allocate_frames,
    core_lists,
    pack_core_list,
    require_die,
)
from tests.st.wse.host_build_graph.dsv41.common.exchange import native as exchange
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.host_binding import (
    encode_bf16,
    resident_dependencies,
)
from tests.st.wse.host_build_graph.dsv41.common.index_cache_binding import index_record_edges, index_target_spans
from tests.st.wse.host_build_graph.dsv41.common.index_traffic import track_transfers
from tests.st.wse.host_build_graph.dsv41.common.peer_binding import (
    Region,
    Uploads,
    _encode_endpoint,
    prepare_sram_peers,
    sram_visible,
)
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint

from .latent_binding import validate_latent_k64, validate_latent_source

POST_NAMES = (
    "reduced",
    "gamma",
    "sine",
    "cosine",
    "ht",
    "rope",
    "output",
    "records",
    "payload",
    "scales",
)
FRAME_FIELDS = (
    "wk",
    "partial",
    "sum_table",
    "record_peer",
    "gamma",
    "sine",
    "cosine",
    "ht",
    "rope",
    "output",
    "records",
)


@dataclass
class Binding:
    worker: object
    arguments: object
    fields: dict
    frames: tuple
    pipeline: bool
    members: tuple
    cores: tuple
    owner: int
    device_ids: tuple
    next_global_offset: int
    delivery: object
    writeback: object
    input_dependencies: tuple
    deferred_input: bool
    rows: int
    quant_mode: int
    observe_input: bool
    traffic: dict
    uploads: object
    writes: tuple
    cache: object
    start: int
    targets: tuple
    prefix: tuple
    latent_image: storage.Image | None
    original: tuple = field(init=False, repr=False)

    def _signature(self):
        return (
            self.worker,
            storage.arguments(self.arguments),
            tuple(self.fields.items()),
            self.frames,
            self.targets,
            id(self.cache),
            self.prefix,
            self.latent_image,
            id(self.delivery),
            id(self.writeback),
            id(self.uploads),
            self.writes,
            self.start,
            self.members,
            tuple(self.cores),
            self.owner,
            self.device_ids,
            self.pipeline,
            self.rows,
            self.quant_mode,
            self.observe_input,
            self.input_dependencies,
            self.deferred_input,
        )

    def __post_init__(self):
        self.original = self._signature()

    def validate(self):
        if self._signature() != self.original:
            raise ValueError("K changed its physical arguments or ordered transport")
        if self.prefix:
            if self.targets != index_target_spans(self.worker, self.cache, self.start, self.rows):
                raise ValueError("K writeback does not match the original ordered pages")
            return
        self.uploads.verify()
        if self.latent_image is not None:
            self.latent_image.require(self.worker, 1)
        if self.writeback is not None:
            if index_generation(self.worker, self.cache) is not self.writeback.generation:
                raise ValueError("K writeback lost its original cache")
            spans = index_target_spans(self.worker, self.cache, self.start, self.rows)
            expected = tuple(storage.region("transfer", e.address, e.nbytes) for row in spans for e in row)
            if expected != self.writeback.targets:
                raise ValueError("K writeback does not match the original ordered pages")
        storage.preflight(self.worker, self.writes)
        for plan in (self.delivery, self.writeback):
            if plan is not None:
                plan.validate()

    @property
    def placement(self):
        return {member: (0, self.cores[rank], self.device_ids[0]) for rank, member in enumerate(self.members)}

    @property
    def outputs(self):
        rank = self.members.index(self.owner)
        if self.pipeline:
            outputs = {
                name: self.fields[rank, name].slice(
                    0, self.rows * (68 if name == "records" else 128 * (4 if name == "partial" else 2))
                )
                for name in ("partial", "rope", "records", *(("output",) if self.quant_mode != 2 else ()))
            }
            if self.quant_mode == 2:
                outputs["output"] = outputs["rope"]
            if self.observe_input:
                outputs["input_k64"] = tuple(self.fields[r, "x"] for r in range(8))
            return outputs
        return {name: self.fields[rank, name] for name in POST_NAMES}


def index_key_arguments(projection, ht, *, rows, quant_mode=2):
    """Bind WK, gamma and position-specific FP32 (cos, sin) pairs to the K producer."""
    weight, gamma, rotation = projection
    angles = np.asarray(rotation, "<f4").reshape(-1, 32, 2)[:rows]

    def bf16(values):
        return np.frombuffer(encode_bf16(values), "<u2").reshape(np.shape(values))

    return dict(
        wk=bf16(weight),
        gamma=bf16(gamma),
        ht=ht,
        quant_mode=quant_mode,
        sine=np.repeat(angles[:, :, 1], 2, axis=1),
        cosine=np.repeat(angles[:, :, 0], 2, axis=1),
    )


def _latent_delivery(memories, devices, fields, members, count, sources, global_offset, kernel_id, *, sharded, pending):
    """Keep every member of the source gather, with split-K ranks colocated for SUM."""
    occupied = {fields[rank, "x"].core for rank in range(len(members))}
    free = iter((child, core) for core in range(30) for child in range(4) if child or core not in occupied)
    regions = []
    for owner, endpoint in sources:
        base = memories[endpoint.child].get_base_addr(coreid=endpoint.core)
        regions.append(Region(owner, endpoint.address.base - base.base, endpoint))
    receivers = []
    for member in range(count):
        spans = []
        if member in members:
            rank = members.index(member)
            dst = fields[rank, "x"]
            if sharded:
                region = regions[rank]
                if region.endpoint.address.base != dst.address.base:
                    spans.append((region.member, region.offset, 0, region.endpoint.nbytes))
            else:
                for row, region in enumerate(regions):
                    spans.append((region.member, region.offset + 128 * rank, row * 128, 128))
        else:
            child, core = next(free)
            dst = Endpoint(memories[child].get_base_addr(coreid=core), 64, child, core, devices[child])
        receivers.append((member, dst, dst, spans))
    return exchange.prepare_regions(
        pending.worker,
        regions,
        receivers,
        memories,
        members=count,
        device_ids=devices,
        global_offset=global_offset,
        kernel_id=kernel_id,
        _pending=pending,
    )


def placement_rows(inputs, *, placement=None):
    """Optimize the eight ordered K slices together with the result owner's destinations."""
    if placement is not None:
        return core_lists(placement, (8, 0, 0, 0))
    members = tuple(inputs.get("k_members", range(8)))
    owner = inputs.get("k_owner", members[0])
    sources = [[] for _ in members]
    shards = inputs.get("latent_k64")
    external = inputs.get("input_bindings")
    latent = inputs.get("latent_source")
    rows = shards["shape"][0] if shards is not None else len(inputs["x"])
    if external is not None or shards is not None:
        for i, member in enumerate(members):
            ep = external[member] if external is not None else shards["endpoints"][shards["owners"][i]]
            if not isinstance(ep, Endpoint):
                raise ValueError("K input requires a valid SRAM Endpoint")
            sources[i].append((ep, rows * 128))
    elif latent is not None:
        for rec in validate_latent_source(latent, rows):
            for group in sources:
                group.append((rec["endpoint"], 128))
    targets = (inputs.get("index_cache") or {}).get("split_k", {}).get("endpoints", {})
    if not targets and not any(sources):
        return core_lists(None, (8, 0, 0, 0))
    # Each mask covers one subset of assigned slices. A Core enters the sweep only once.
    costs = {0: (0, 0, 0, (30,) * 8)}
    for core in range(30):
        saved = []
        for rank, member in enumerate(members):
            total = sum(n for ep, n in sources[rank] if (ep.child, ep.core) == (0, core))
            if member == owner:
                total += 68 * rows * sum((ep.child, ep.core) == (0, core) for ep in targets.values())
            saved.append(total)
        for mask, (cost, moved, changed, positions) in tuple(costs.items()):
            for rank, value in enumerate(saved):
                bit = 1 << rank
                if mask & bit:
                    continue
                candidate = (
                    cost - value,
                    moved + (core != rank),
                    changed + (bit if core != rank else 0),
                    (*positions[:rank], core, *positions[rank + 1 :]),
                )
                if mask | bit not in costs or candidate < costs[mask | bit]:
                    costs[mask | bit] = candidate
    return (costs[255][3], (), (), ())


def pipeline_field_sizes(inputs, *, member, owner, rows):
    """A packed X tile followed by a bounded workspace for this particular projection role."""
    members = tuple(inputs.get("k_members", range(8)))
    rank = members.index(member)
    sizes = [("x", 16384), ("header", 64), ("wk", 16384), ("partial", 65536)]
    if (rank - members.index(owner)) % 8 < rows:
        sizes.append(("sum_table", 8 * 40))
    if "prefix_rows" in inputs and member != owner:
        sizes.append(("record_peer", 40))
    if member == owner:
        sizes.extend((("gamma", 256), ("sine", rows * 256), ("cosine", rows * 256)))
        if inputs.get("quant_mode") != 2:
            sizes.append(("ht", 32768))
        sizes.append(("rope", rows * 256))
        if inputs.get("quant_mode") != 2:
            sizes.append(("output", rows * 256))
        sizes.append(("records", rows * 68))
    return tuple(sizes)


def _header(fields, rank, pages, start, rows):
    base = fields[rank, "header"].address.base
    offsets = tuple(fields[rank, name].address.base - base if (rank, name) in fields else 0 for name in FRAME_FIELDS)
    words = []
    for name in ("split_table", "combined_table"):
        if pages is None:
            words.extend((0, 0))
        else:
            table = pages[name]
            words.extend((int(table[start // 128]), int(table[(start + rows - 1) // 128])))
    return struct.pack("<16I", *offsets, *words, start % 128)


def _arg_list(frames, fields, cores, members, owner, rows, mode, inputs, pages, start):
    args = TaskArgs()
    if not frames:
        for i, name in enumerate(POST_NAMES):
            args.add_tensor(fields[0, name].tensor(), TensorArgType.INPUT if i < 5 else TensorArgType.INOUT)
        scalars = (mode, *pack_core_list(cores))
    else:
        for r, frame in enumerate(frames):
            args.add_tensor(frame.tensor(), TensorArgType.INOUT)
            args.add_tensor(fields[r, "x"].tensor(shapes=(128, 64), dtype=DataType.BFLOAT16), TensorArgType.INPUT)
        if pages is not None:
            for r, core in enumerate(cores):
                for name in ("split_k", "split_s", "combined_k"):
                    value = pages[name]
                    if value["owner_placement"][r] != (0, core):
                        raise ValueError("K in-place replica must reside on its receiving Core")
                    args.add_tensor(value["pending"][r].tensor, TensorArgType.INOUT)
        scalars = (
            8,
            rows,
            mode,
            members.index(owner),
            inputs.get("group_id", 0),
            inputs.get("kernel_id", 4),
            int(pages is not None),
            start,
            *pack_core_list(cores),
        )
    for value in scalars:
        args.add_scalar(value)
    return args


def _validate_arrays(inputs, rows, pipeline, source_x):
    required = dict(gamma=((128,), "<u2"), sine=((rows, 64), "<f4"), cosine=((rows, 64), "<f4"), ht=((128, 128), "<u2"))
    if pipeline:
        required["wk"] = ((128, 512), "<u2")
        if source_x:
            required["x"] = ((rows, 512), "<u2")
    else:
        required["reduced"] = ((3, 128), "<f4")
    for name, (shape, dtype) in required.items():
        if name not in inputs:
            raise ValueError("missing required K input: " + name)
        value = np.asarray(inputs[name])
        if value.shape != shape or value.dtype != np.dtype(dtype):
            raise ValueError("invalid K input shape or dtype: " + name)
        finite = (value.astype(np.uint32) << 16).view(np.float32) if dtype == "<u2" else value
        if not np.isfinite(finite).all():
            raise ValueError("nonfinite K input: " + name)


def _protected(worker, memories, devices, live_endpoints, source_records, external, shards, cache):
    for child, (memory, device) in enumerate(zip(memories, devices, strict=True)):
        root = worker.device_memory(worker_id=child).get_base_addr(coreid=0)
        physical = memory.get_base_addr(deviceid=device, coreid=0)
        if (
            root.identity != physical.identity
            or root.base != physical.base
            or memory.get_base_addr(coreid=0).identity != root.identity
        ):
            raise ValueError(f"K child {child} does not own its declared physical Device")
    protected = [*live_endpoints, *(r["endpoint"] for r in source_records or ()), *(external or {}).values()]
    if shards is not None:
        protected.extend(shards["endpoints"].values())
    for value in (cache or {}).values():
        if isinstance(value, dict):
            protected.extend(value.get("endpoints", {}).values())
    for ep in protected:
        if not isinstance(ep, Endpoint) or ep.device_id != devices[ep.child]:
            raise ValueError("K endpoint physical Device differs from its child binding")
        w = memories[ep.child].get_base_addr(coreid=ep.core)
        relative = ep.address.base - w.base
        if (
            ep.address.identity.owner_instance_id != w.identity.owner_instance_id
            or relative < 0
            or relative + ep.nbytes > w.nbytes
        ):
            raise ValueError("K endpoint exceeds its actual Core application SRAM")
        if ep.address.identity != w.identity:
            memories[ep.child].bind_input(ep.tensor(), shape=(ep.nbytes,), dtype=DataType.UINT8)

    return protected


def _storage(inputs, memories, devices, members, owner, cores, rows, protected, batch, workspace_offset):
    pipeline = "wk" in inputs
    fields, frames = {}, []
    plans = []
    for member in members:
        if pipeline:
            sizes = pipeline_field_sizes(inputs, member=member, owner=owner, rows=rows)
        else:
            sizes = tuple((n, np.asarray(inputs[n]).nbytes) for n in POST_NAMES[:5]) + (
                ("rope", 768),
                ("output", 768),
                ("records", 204),
                ("payload", 192),
                ("scales", 12),
            )
        plan = {}
        end = 0
        for name, size in sizes:
            at = (end + 63) // 64 * 64
            plan[name] = (at, size)
            end = at + size
        plans.append((plan, end))

    if batch is not None:
        sites = (cores, (), (), ())
        x_alloc, _ = allocate_frames(batch, memories, sites, 16384)
        allocated, _ = allocate_frames(batch, memories, sites, ([length - 16384 for _, length in plans], (), (), ()))
    for rank, (plan, end) in enumerate(plans):
        core = cores[rank]
        if batch is not None:
            x = x_alloc[0][rank]
            base = allocated[0][rank]
        else:
            x = memories[0].get_base_addr(coreid=core) + workspace_offset
            base = x + (16384 if pipeline else 0)
        if pipeline:
            frames.append(Endpoint(base, end - 16384, 0, core, devices[0]))
        for name, (at, n) in plan.items():
            address = x if name == "x" else base + (at - 16384 if pipeline else at)
            ep = Endpoint(address, n, 0, core, devices[0])
            if any(
                (e.child, e.core) == (0, core)
                and max(e.address.base, address.base) < min(e.address.base + e.nbytes, address.base + n)
                for e in protected
            ):
                raise ValueError("K workspace overlaps a live resident Endpoint; choose a disjoint workspace_offset")
            fields[rank, name] = ep

    return fields, tuple(frames)


def _initialize_fields(batch, inputs, fields, members, owner, rows, uploads):
    writes, prefix = [], []
    external, latent, shards = (inputs.get(name) for name in ("input_bindings", "latent_source", "latent_k64"))
    cache = inputs.get("index_cache")
    start = inputs.get("start", 0)
    pipeline = "wk" in inputs

    def view(e):
        return batch.view(e.tensor(), child=e.child, core=e.core, address=e.address)

    def static(ep, payload):
        if len(payload) != ep.nbytes:
            raise ValueError("K field preflight and binding sizes differ")
        if batch is None:
            uploads.add(upload, ep.address, payload)
        else:
            batch.write(view(ep), payload)

    def bind_x(rank, e):
        if batch is not None:
            p = batch.view(
                e.tensor(shapes=(rows, 64), dtype=DataType.BFLOAT16), child=0, core=e.core, address=e.address
            )
            prefix.append(p)
            batch.runtime_write(p)
            batch.zero(view(e.slice(128 * rows, e.nbytes - 128 * rows)))
        elif external is None and latent is None and shards is None:
            cols = np.asarray(inputs["x"])[:, 64 * rank : 64 * (rank + 1)]
            static(e, np.pad(cols, ((0, 128 - rows), (0, 0))).tobytes())
        else:
            if external is not None:
                src = external[members[rank]]
                if not isinstance(src, Endpoint) or src.nbytes != e.nbytes:
                    raise ValueError("K external X must bind a complete padded native Endpoint")
                # External callers do not provide a certificate for the unused M128 tail.
            static(e.slice(128 * rows, e.nbytes - 128 * rows), bytes(e.nbytes - 128 * rows))

    for (rank, name), e in fields.items():
        if name == "x":
            bind_x(rank, e)
        elif name == "header":
            static(e, _header(fields, rank, cache if batch is not None else None, start, rows))
        elif name == "wk":
            static(e, np.ascontiguousarray(inputs["wk"][:, 64 * rank : 64 * (rank + 1)]).tobytes())
        elif name in POST_NAMES[:5]:
            static(e, np.ascontiguousarray(inputs[name]).tobytes())
        elif name not in ("sum_table", "record_peer"):
            writes.append(storage.region(name, e.address, e.nbytes))
            if batch is not None:
                batch.runtime_write(view(e))

    if pipeline:
        partials = [fields[i, "partial"].slice(0, rows * 512) for i in range(8)]
        tables = [ep for (_, name), ep in fields.items() if name == "sum_table"]
        if batch is not None:
            prepare_sram_peers(
                batch, name="K partial", sources=[view(e) for e in partials], targets=[view(e) for e in tables]
            )
            prepare_sram_peers(
                batch,
                name="K records",
                sources=[view(fields[members.index(owner), "records"])],
                targets=[view(ep) for (_, name), ep in fields.items() if name == "record_peer"],
            )
        else:
            memory = uploads.worker.device_memory(worker_id=0)
            if not all(sram_visible(memory, e) for e in partials):
                raise ValueError("K partial SRAM is outside the admitted physical domain")
            packed = b"".join(_encode_endpoint(e.address.base, e.nbytes, e.device_id, e.core) for e in partials)
            for table in tables:
                static(table, packed)
    return tuple(writes), tuple(prefix)


def _roles(worker, inputs, batch, devices, placement):
    pipeline = "wk" in inputs
    members = tuple(inputs.get("k_members", range(8))) if pipeline else (0,)
    count = inputs.get("resident_cores", 120)
    if type(count) is not int or not 8 <= count <= 120:
        raise ValueError("invalid K resident count")
    owner = inputs.get("k_owner", members[0] if members else 0)
    if pipeline and (
        len(members) != 8
        or len(set(members)) != 8
        or any(type(m) is not int or not 0 <= m < count for m in members)
        or owner not in members
    ):
        raise ValueError("K requires eight ordered distinct logical members and one member owner")
    external, latent, shards = (inputs.get(name) for name in ("input_bindings", "latent_source", "latent_k64"))
    observe_input = inputs.get("observe_input", False)
    prefix_rows = inputs.get("prefix_rows")
    if sum(x is not None for x in (external, latent, shards, prefix_rows)) > 1:
        raise ValueError("choose one K input binding")
    if observe_input and external is not None:
        raise ValueError("K input observation requires a local operand allocation")
    latent_image = validate_latent_k64(worker, shards, count, devices) if shards is not None else None
    cache = inputs.get("index_cache")
    if (
        (batch is None) != (prefix_rows is None)
        or batch is not None
        and (prefix_rows != 4 or cache is None or placement is None)
    ):
        raise ValueError("pending K inputs require four actual rows, placement and index destinations")
    if not pipeline and cache is not None:
        raise ValueError("index cache publication belongs to the K pipeline")
    if pipeline:
        shape = (prefix_rows, 64) if prefix_rows else shards["shape"] if shards else np.asarray(inputs["x"]).shape
        rows = shape[0] if len(shape) == 2 else 0
        if not 1 <= rows <= 8:
            raise ValueError("K pipeline requires 1..8 rows")
    else:
        rows = 3
    mode = inputs.get("quant_mode", 0)
    if mode not in ((0, 1, 2) if pipeline else (0, 1)):
        raise ValueError("invalid K quantization mode")
    _validate_arrays(inputs, rows, pipeline, shards is None and prefix_rows is None)
    if external is not None and set(external) != set(members):
        raise ValueError("external K input bindings must cover exactly the ordered members")
    return pipeline, members, count, owner, external, latent, shards, observe_input, cache, rows, mode, latent_image


def _prepare_delivery(
    inputs, source_records, fields, members, memories, global_offset, dependencies, uploads, rows, count
):
    external, shards = inputs.get("input_bindings"), inputs.get("latent_k64")
    if source_records:
        sources = [(r["owner"], r["endpoint"]) for r in source_records]
    elif shards:
        sources = [(r, shards["endpoints"][r].slice(0, 128 * rows)) for r in shards["owners"]]
    elif external is not None:
        sources = [(r, external[r].slice(0, 128 * rows)) for r in members]
    else:
        return None, global_offset
    delivery = _latent_delivery(
        memories,
        uploads.devices,
        fields,
        members,
        count,
        sources,
        global_offset,
        inputs.get("gather_kernel_id", 1),
        sharded=source_records is None,
        pending=uploads,
    )
    if source_records:
        uploads.borrow(r["endpoint"] for r in source_records if isinstance(r["ready_after_task"], RunHandle))
    elif not dependencies:
        uploads.borrow(r.endpoint for r in delivery.region_binding.regions)
    uploads.overwrite(delivery.writes)
    return delivery, delivery.next_global_offset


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
    binding_type=Binding,
):
    """Prepare field and transfer plans before any queued copy is issued."""
    batch = worker if isinstance(worker, SramBinding) else None
    worker = batch.worker if batch is not None else worker
    devices = tuple(device_ids)
    pipeline, members, count, owner, external, latent, shards, observe_input, cache, rows, mode, latent_image = _roles(
        worker, inputs, batch, devices, placement
    )
    source_records = validate_latent_source(latent, rows) if latent is not None else None
    for record in source_records or ():
        if isinstance(record["ready_after_task"], RunHandle):
            record["ready_after_task"].wait()
    dependencies = resident_dependencies({"latent_k64": shards})
    cores = (placement_rows(inputs, placement=placement) if pipeline else core_lists(placement, (1, 0, 0, 0)))[0]
    memories = tuple(memories or require_die(worker, devices))
    if type(workspace_offset) is not int or workspace_offset < 0 or workspace_offset % 64:
        raise ValueError("K workspace_offset must be nonnegative and 64-byte aligned")
    if len(memories) != 4 or len(set(devices)) != 4 or len(devices) != 4:
        raise ValueError("K requires four distinct actual Device memory views")
    protected = _protected(worker, memories, devices, live_endpoints, source_records, external, shards, cache)
    uploads = Uploads(worker, memories, devices) if batch is None else None
    if latent_image is not None:
        uploads.protect(latent_image)
        latent_image.require(worker, 1)
    start = inputs.get("start", 0)
    targets = ()
    if cache is not None:
        targets = index_target_spans(worker, cache, start, rows)
        if batch is None:
            generation = index_generation(worker, cache)
            uploads.protect(generation)
            storage.preflight(
                worker,
                (storage.region("K writeback", e.address, e.nbytes) for row in targets for e in row),
                permit=inputs.get("index_write"),
            )
        elif any(len(row) != 32 for row in targets):
            raise ValueError("K requires the eight local paired cache layouts")

    fields, frames = _storage(
        inputs, memories, devices, members, owner, cores, rows, protected, batch, workspace_offset
    )
    writes, prefix = _initialize_fields(batch, inputs, fields, members, owner, rows, uploads)
    storage.preflight(worker, writes, disjoint=True)
    writeback = None
    deferred_input = False
    if source_records:
        dependencies = tuple(
            r["ready_after_task"] for r in source_records if isinstance(r["ready_after_task"], TaskHandle)
        )
        deferred_input = any(type(r["ready_after_task"]) is int for r in source_records)
    traffic = {}
    if cache is not None:
        records = fields[members.index(owner), "records"]
        traffic = track_transfers(
            records=(records,),
            **{
                name: tuple(cache[name]["endpoints"][o] for o in cache[name]["owners"])
                for name in ("split_k", "split_s", "combined_k")
            },
        )
        if batch is None:
            writeback = tensor_transfer.prepare(
                worker,
                index_record_edges(worker, cache, start, [records.slice(68 * i, 68) for i in range(rows)]),
                memories,
                device_ids=devices,
                global_offset=global_offset,
                permit=inputs.get("index_write"),
                generation=generation,
            )
            uploads.publications.extend(writeback.published_spans)
            global_offset = writeback.next_global_offset
    delivery, global_offset = _prepare_delivery(
        inputs, source_records, fields, members, memories, global_offset, dependencies, uploads, rows, count
    )
    args = _arg_list(
        frames,
        fields,
        cores,
        members,
        owner,
        rows,
        mode,
        inputs,
        cache if batch is not None else None,
        start,
    )
    return binding_type(
        worker,
        args,
        fields,
        tuple(frames),
        pipeline,
        members,
        cores,
        owner,
        devices,
        global_offset,
        delivery,
        writeback,
        dependencies,
        deferred_input,
        rows,
        mode,
        observe_input,
        traffic,
        uploads,
        tuple(writes),
        cache,
        start,
        targets,
        tuple(prefix),
        latent_image,
    )
