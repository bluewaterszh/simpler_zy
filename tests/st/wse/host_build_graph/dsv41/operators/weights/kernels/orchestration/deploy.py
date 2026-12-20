# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Prepare K64 operands, row owners and their physical SRAM tables."""

from contextlib import ExitStack
from dataclasses import dataclass, field

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType

from .....common import fixed_global_regions as storage
from .....common import host_binding, peer_binding
from .....common.deployment import allocate_frames, pack_core_list, place_blocks, require_die
from .....common.exchange import native as exchange
from .....common.tensor_transfer import Endpoint
from . import layout as L
from .upstream_input import transfers, validate_source

OWNER = 37


def mapping(config):
    members = tuple(config.get("weight_members", range(L.RANKS)))
    owner = config.get("weight_owner", OWNER)
    if (
        len(members) != L.RANKS
        or any(type(m) is not int or m < 0 for m in members)
        or len(set(members)) != L.RANKS
        or type(owner) is not int
        or owner not in members
    ):
        raise ValueError("invalid weights membership/owner")
    return members, owner


def _resident_slots(norm):
    """Reserve each available norm Core once, then fill the remaining K64 ranks."""
    chosen = [None] * L.RANKS
    used = [set() for _ in range(4)]
    for rank, ep in enumerate(norm):
        row = used[ep.child]
        if len(row) < L.BLOCKS and ep.core not in row:
            chosen[rank] = (ep.child, ep.core)
            row.add(ep.core)
    for rank, slot in enumerate(chosen):
        if slot is not None:
            continue
        child = min(
            (c for c, row in enumerate(used) if len(row) < L.BLOCKS),
            key=lambda c: (c != norm[rank].child, c != rank % 4, c),
        )
        core = next(k for k in range(30) if k not in used[child])
        chosen[rank] = (child, core)
        used[child].add(core)
    return tuple(chosen)


def _locations(inputs, placement, norm):
    members, owner = mapping(inputs)
    count = inputs.get("resident_cores", 120)
    if type(count) is not int or not 80 <= count <= 120 or max(members) >= count:
        raise ValueError("weights membership exceeds the resident scope")
    if norm is not None and placement is None and "weight_members" not in inputs:
        slots = _resident_slots(norm)
    else:
        slots = tuple(place_blocks(((m % 4, m // 4) for m in members), placement))
    ranks = tuple(tuple(r for r, (child, _) in enumerate(slots) if child == c) for c in range(4))
    if len(set(slots)) != L.RANKS or any(len(row) != L.BLOCKS for row in ranks):
        raise ValueError("source placement requires twenty participants per Device")
    return members, members.index(owner), slots, ranks


def _arguments(placement, ranks, arenas, operands, devices, kernel, group):
    scalars = [L.BLOCKS, 0, kernel, group, *devices]
    for row in ranks:
        scalars.extend(pack_core_list(placement[r][1] for r in row))
    result = []
    for row in ranks:
        a = TaskArgs()
        for rank in row:
            a.add_tensor(arenas[rank].tensor(), TensorArgType.INOUT)
            a.add_tensor(operands[rank], TensorArgType.INPUT)
        for value in scalars:
            a.add_scalar(value)
        result.append(a)
    return tuple(result)


def _view(batch, endpoint):
    return batch.view(endpoint.tensor(), child=endpoint.child, core=endpoint.core, address=endpoint.address)


@dataclass
class Prepared:
    worker: object
    device_ids: tuple
    placement: tuple
    ranks: tuple
    frames: tuple
    arenas: tuple
    allocations: tuple
    arguments: tuple
    inputs: tuple
    partials: tuple
    reduced: tuple
    weight: Endpoint
    tables: tuple
    owner: int
    writes: tuple
    cleanup: ExitStack
    uploads: object = None
    transfers: object = None
    next_global_offset: int = 0
    input_dependencies: tuple = ()
    deferred_input: bool = False
    original: tuple = field(init=False, repr=False)

    def _signature(self):
        return (
            self.worker,
            self.device_ids,
            self.placement,
            self.ranks,
            self.arenas,
            self.allocations,
            tuple(storage.arguments(a) for a in self.arguments),
            self.inputs,
            self.partials,
            self.reduced,
            self.weight,
            self.tables,
            self.owner,
            self.writes,
            self.uploads,
            self.transfers,
            self.input_dependencies,
            self.deferred_input,
            tuple((f.control(), tuple(f.offsets.items()), f.extent) for f in self.frames),
        )

    def __post_init__(self):
        self.original = self._signature()

    @property
    def addresses(self):
        return tuple(a.address for a in self.arenas)

    @property
    def images(self):
        return (self.uploads.image,)

    def validate(self):
        if self._signature() != self.original:
            raise ValueError("weights changed its prepared operands")
        if self.uploads is not None:
            self.uploads.verify()
            storage.preflight(self.worker, self.writes)
        if self.transfers is not None:
            self.transfers.validate()

    def output_bindings(self):
        return {"weights": [(self.weight.address, self.weight.nbytes)]}


def _transport(worker, source, members, memories, count, targets, uploads, devices, cursor, kernel_id):
    regions, spans = transfers(source, members, memories, count)
    remote = {
        r
        for r, (target, shard) in enumerate(zip(targets, source["shards"], strict=True))
        if not host_binding.same_span(target, shard["endpoint"].slice(0, 1024))
    }
    if not remote:
        return None
    used = {source["shards"][r]["owner"] for r in remote}
    occupied = {(ep.child, ep.core) for ep in targets}
    free = iter((c, k) for k in range(30) for c in range(4) if (c, k) not in occupied)
    receivers = []
    for owner in range(count):
        if owner in members:
            r = members.index(owner)
            target = targets[r]
            pieces = spans[owner] if r in remote else ()
        else:
            child, core = next(free)
            target = Endpoint(memories[child].get_base_addr(coreid=core), 1, child, core, devices[child])
            pieces = ()
        receivers.append((owner, target, target, pieces))
    return exchange.prepare_regions(
        worker,
        [p for p in regions if p.member in used],
        receivers,
        memories,
        members=count,
        device_ids=devices,
        global_offset=cursor,
        kernel_id=kernel_id,
        _pending=uploads,
    )


def _normalized(worker, inputs, batch, norm_operands, projection):
    source = None
    norm = None
    if norm_operands is not None:
        if (
            batch is None
            or batch.worker is not worker
            or len(norm_operands) != 80
            or inputs.get("input_source") is not None
        ):
            raise ValueError("weights needs one same-batch norm view per rank")
        for operand in norm_operands:
            if (
                not operand.contiguous
                or operand.address is None
                or tuple(operand.tensor.shapes) != (8, 64)
                or DataType(operand.tensor.dtype) != DataType.BFLOAT16
                or operand.nbytes != 1024
            ):
                raise ValueError("weights requires BF16[8,64] norm shards")
            batch.retain(operand)
        norm = tuple(Endpoint(v.address, v.nbytes, v.child, v.core, v.device) for v in norm_operands)
    elif inputs.get("input_source") is not None:
        source = validate_source(worker, inputs["input_source"])
        norm = tuple(s["endpoint"] for s in source["shards"])
    if norm is not None and not projection:
        raise ValueError("bound X requires projection_pipeline")
    return source, norm


def _allocate(batch, worker, memories, devices, plans, slots, ranks, arena_offset):
    cleanup = ExitStack()
    if batch is None:
        uploads = peer_binding.Uploads(worker, memories, devices)
        addresses = [memories[c].get_base_addr(coreid=k) + arena_offset for c, k in slots]
    else:
        uploads = None
        alloc, cleanup = allocate_frames(
            batch,
            memories,
            [[slots[r][1] for r in row] for row in ranks],
            [[plans[r].extent for r in row] for row in ranks],
        )
        addresses = [None] * 80
        for row, allocated in zip(ranks, alloc, strict=True):
            for rank, address in zip(row, allocated, strict=True):
                addresses[rank] = address
    full = tuple(Endpoint(a, p.extent, c, k, devices[c]) for a, p, (c, k) in zip(addresses, plans, slots, strict=True))
    arenas = tuple(e.slice(0, p.size) for e, p in zip(full, plans, strict=True))
    return arenas, full, cleanup, uploads


def _writers(batch, uploads, memories, plans, arenas, writes, tables):
    def write(ep, payload):
        if len(payload) != ep.nbytes:
            raise ValueError("weights physical span differs from encoded bytes")
        if batch is None:
            uploads.add(exchange.upload, ep.address, payload)
        else:
            batch.write(_view(batch, ep), payload)

    def output(ep):
        writes.append(storage.region("weights output", ep.address, ep.nbytes))
        if batch is not None:
            batch.runtime_write(_view(batch, ep))

    def table(rank, name, sources):
        target = arenas[rank].slice(plans[rank].offsets[name], len(sources) * peer_binding.ENDPOINT_BYTES)
        tables.append((name, rank, target, sources))
        if batch is None:
            if not all(peer_binding.sram_visible(memories[target.child], e) for e in sources):
                raise ValueError("weights peer must be visible in the shared SRAM domain")
            write(
                target,
                b"".join(peer_binding._encode_endpoint(e.address.base, e.nbytes, e.device_id, e.core) for e in sources),
            )
        else:
            peer_binding.prepare_sram_peers(
                batch, name=name, sources=[_view(batch, e) for e in sources], targets=[_view(batch, target)]
            )

    return write, output, table


def _validate_options(inputs, arena_offset, group_id):
    projection = inputs["mode"] == "projection_pipeline"
    if inputs["mode"] not in ("projection_pipeline", "sum_fixture"):
        raise ValueError("unknown weights mode")
    if type(arena_offset) is not int or arena_offset < 0 or arena_offset % 64:
        raise ValueError("weights requires an aligned nonnegative arena offset")
    kernel = inputs.get("kernel_id", 0)
    if type(kernel) is not int or not 0 <= kernel <= 0xFFFFFFFF or type(group_id) is not int or not 0 <= group_id < 8:
        raise ValueError("invalid weights kernel or Group ID")
    return projection, kernel


def prepare(
    worker,
    inputs,
    *,
    device_ids,
    placement=None,
    global_offset=0,
    arena_offset=0,
    batch=None,
    norm_operands=None,
    group_id=3,
    binding_type=Prepared,
):
    devices = tuple(device_ids)
    projection, kernel = _validate_options(inputs, arena_offset, group_id)
    source, norm = _normalized(worker, inputs, batch, norm_operands, projection)
    memories = tuple(require_die(worker, devices))
    members, owner, slots, ranks = _locations(inputs, placement, norm)
    fixtures = inputs["fixtures"]
    if len(fixtures) != 80:
        raise ValueError("one logical input per member required")
    local = tuple(
        norm is not None
        and (norm[r].child, norm[r].core) == slots[r]
        and (source is None or source["shards"][r].get("row_stride_bytes", 128) == 128)
        for r in range(80)
    )
    if batch is not None and not all(local):
        raise ValueError("weights requires local normalized-X for every projected rank")
    plans = tuple(
        L.frame(r, owner, devices[child], projection=projection, input_bytes=not local[r])
        for r, (child, _) in enumerate(slots)
    )
    arenas, full, cleanup, uploads = _allocate(batch, worker, memories, devices, plans, slots, ranks, arena_offset)
    live = [(f"norm[{i}]", e) for i, e in enumerate(norm or ())]
    host_binding.validate(memories, devices, live=live, writes=[(f"weights[{i}]", e) for i, e in enumerate(full)])
    storage.preflight(worker, (storage.region("weights", e.address, e.nbytes) for e in full), disjoint=True)
    writes = []
    tables = []

    write, output, table = _writers(batch, uploads, memories, plans, arenas, writes, tables)
    targets = []
    operands = []
    partials = []
    for r, (f, e, data) in enumerate(zip(plans, full, fixtures, strict=True)):
        write(e.slice(0, L.CONTROL.size), f.control())
        if projection:
            w = np.asarray(data["w"], dtype="<u2")
            if w.shape != (64, 32):
                raise ValueError("expected BF16 W[64,32]")
            write(e.slice(f.offsets["wt"], 4096), w.T.tobytes())
            target = norm[r].slice(0, 1024) if local[r] else e.slice(f.offsets["input"], 1024)
            if norm is None:
                x = np.asarray(data["x"], dtype="<u2")
                if x.shape != (8, 64):
                    raise ValueError("expected BF16 X[8,64]")
                write(target, x.tobytes())
            partial = e.slice(f.offsets["partial"], 1024)
            output(partial)
            operands.append(
                norm_operands[r].tensor
                if norm_operands is not None
                else target.tensor(shapes=(8, 64), dtype=DataType.BFLOAT16)
            )
        else:
            target = e.slice(f.offsets["input"], 1024)
            write(target, np.ascontiguousarray(data, dtype="<f4").reshape(8, 32).tobytes())
            partial = target
            if f.row < 8:
                output(e.slice(f.offsets["partial"], 1024 if r == owner else 128))
            operands.append(target.tensor(shapes=(8, 32), dtype=DataType.FLOAT32))
        targets.append(target)
        partials.append(partial)
    reduced = []
    for row in range(8):
        rank = (owner + row) % 80
        table(rank, "reduction", tuple(ep.slice(128 * row, 128) for ep in partials))
        reduced.append(arenas[rank].slice(plans[rank].reduced_offset(), 128))
    table(owner, "gather", tuple(reduced[1:]))
    result = arenas[owner].slice(plans[owner].offsets["result"], 512)
    output(result)
    options = {}
    if source is not None:
        if not source["dependencies"] and source.get("producer_stage") is None:
            uploads.borrow(norm)
        plan = _transport(
            worker,
            source,
            members,
            memories,
            inputs.get("resident_cores", 120),
            targets,
            uploads,
            devices,
            global_offset,
            inputs.get("gather_kernel_id", 1),
        )
        if plan is not None:
            uploads.overwrite(plan.writes)
            global_offset = plan.next_global_offset
        options.update(
            transfers=plan,
            input_dependencies=source["dependencies"],
            deferred_input=source.get("producer_stage") is not None,
        )
    return binding_type(
        worker,
        devices,
        slots,
        ranks,
        plans,
        arenas,
        full,
        _arguments(slots, ranks, arenas, operands, devices, kernel, group_id),
        tuple(targets),
        tuple(partials),
        tuple(reduced),
        result,
        tuple(tables),
        owner,
        tuple(writes),
        cleanup,
        uploads=uploads,
        next_global_offset=global_offset,
        **options,
    )
