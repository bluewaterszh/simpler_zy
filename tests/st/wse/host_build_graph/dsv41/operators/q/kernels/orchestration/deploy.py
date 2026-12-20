# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Source Q private wire packing and native deployment."""

import struct
from dataclasses import dataclass, field, replace

import numpy as np
from simpler.task_interface import DataType, TaskHandle
from simpler.worker import RunHandle

from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as storage
from tests.st.wse.host_build_graph.dsv41.common.deployment import allocate_frames, core_lists, require_die
from tests.st.wse.host_build_graph.dsv41.common.exchange import native as exchange
from tests.st.wse.host_build_graph.dsv41.common.frontend_plan import make_q_inputs as make_inputs
from tests.st.wse.host_build_graph.dsv41.common.frontend_plan import q_core_count as core_count
from tests.st.wse.host_build_graph.dsv41.common.frontend_plan import (
    resident_roles,
)
from tests.st.wse.host_build_graph.dsv41.common.peer_binding import Region, Uploads, prepare_sram_peers
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.common.topology import COLUMNS, CORES, RETICLES, ROWS

from . import layout as L
from .qa_norm_input import transfers as input_transfers
from .qa_norm_input import validate_source

__all__ = ["make_inputs", "core_count", "prepare", "GUARD", "NATIVE_FIELDS", "pack_initial_states"]


def placement_of(owner, cores):
    """Full die is device-major. Smaller scopes stay interleaved across four Devices."""
    if cores == CORES:
        return divmod(owner, ROWS * COLUMNS)
    return owner % RETICLES, owner // RETICLES


def owner_at(child, block, cores):
    if cores == CORES:
        return child * ROWS * COLUMNS + block
    return RETICLES * block + child


def validate_residents(cores, scope_owners, roles):
    if type(cores) is not int or cores < 1 or cores % RETICLES or cores > CORES:
        raise ValueError("Q resident owners must be a positive multiple of four, at most 120")
    owners = tuple(scope_owners)
    if len(owners) != cores or any(type(owner) is not int for owner in owners) or set(owners) != set(range(cores)):
        raise ValueError("Q scope requires a permutation of every resident owner")
    if any(type(role) is not int or not 0 <= role < cores for role in roles):
        raise ValueError("Q role falls outside the resident owner set")
    return owners


GUARD = 0xA5


def landing_spans(plan, phase, offset, count):
    """Yield logical offsets, padded destination offsets and contiguous lengths."""
    end = offset + count
    while offset < end:
        if phase == 0:
            boundary = plan.query_count * plan.qr_width
            physical = offset if offset < boundary else 64 * plan.qr_width + offset - boundary
            stop = min(end, boundary) if offset < boundary else end
        elif phase == 1:
            query_bytes = plan.q_width * 2
            query, within = divmod(offset, query_bytes)
            physical = query * 64 * 128 * 2 + within
            stop = min(end, (query + 1) * query_bytes)
        else:
            physical, stop = offset, end
        yield offset, physical, stop - offset
        offset = stop


def pack_initial_states(inputs, cores):
    """Pack logical arrays into the device ABI without computing expected outputs."""
    p = inputs["plan"]
    p.validate()
    q, k, _n = p.query_count, p.qr_width, p.q_width
    stride = inputs["phase_stride"]
    wp = inputs["weight_payload"]
    ws = inputs["weight_scales"]
    sine = inputs["sine"]
    cosine = inputs["cosine"]
    initial_sources = inputs["sources"]
    states = []
    for c in range(cores):
        qt = []  # QR shards are prequantized.
        bt = []
        for t in p.qb_tasks:
            if t.core == c:
                bt.extend((t.rows, (b, b + 64)) for b in range(t.channels[0], t.channels[1], 64))
        posts = [qi for qi, receivers in enumerate(p.li_receivers) if c in receivers]
        task_bytes = b"".join(struct.pack("<4I", *t.rows, *t.channels) for t in qt)
        task_bytes += b"".join(struct.pack("<4I", *rows, *channels) for rows, channels in bt)
        task_bytes += b"".join(struct.pack("<4I", qi, qi + 1, 0, p.heads) for qi in posts)
        header = struct.pack(
            "<10I",
            1,
            inputs["mode"],
            q,
            k,
            p.heads,
            inputs["quant_mode"],
            len(qt),
            len(bt),
            len(posts),
            stride,
        )
        wb = b"".join(wp[b:en].tobytes() for rows, (b, en) in bt)
        sb = b"".join(ws[b:en].tobytes() for rows, (b, en) in bt)
        destination = np.full(4 * stride, GUARD, np.uint8)
        destination[64 : 64 + 64 * k] = 0
        destination[64 + 64 * k : 64 + 64 * k + 64 * k // 32] = 127
        destination[stride + 64 : stride + 64 + q * 64 * 128 * 2] = 0
        record_bytes = np.full(128 + q * p.heads * 68, GUARD, np.uint8)
        rotates = inputs["mode"] and any(begin % 128 for _, (begin, _) in bt)
        transforms = inputs["mode"] and posts and inputs["quant_mode"] != 2
        initial = dict(
            header=header,
            tasks=task_bytes,
            source=initial_sources[c].tobytes(),
            destination=destination.tobytes(),
            qb_weights=wb,
            qb_scales=sb,
            sine=sine[:16].tobytes() if rotates or transforms else b"",
            cosine=cosine[:16].tobytes() if rotates else b"",
            hadamard=inputs["hadamard_transpose"].tobytes() if transforms else b"",
            records=record_bytes.tobytes(),
        )
        states.append(initial)
    return states


NATIVE_FIELDS = (
    "header",
    "tasks",
    "source",
    "destination",
    "qb_weights",
    "qb_scales",
    "sine",
    "cosine",
    "hadamard",
    "records",
)


@dataclass
class Binding:
    worker: object
    arguments: tuple
    fields: dict
    gathers: tuple
    counts: tuple
    placement: tuple
    next_global_offset: int
    inputs: dict
    qr_source: object
    input_dependencies: tuple
    deferred_input: bool
    allocations: tuple
    arenas: tuple
    uploads: object
    writes: tuple
    original: tuple = field(init=False, repr=False)

    def _signature(self):
        tasks = tuple(tuple(storage.arguments(args) for args in stage) for stage in self.arguments)
        return (
            self.worker,
            tasks,
            tuple(self.fields.items()),
            self.gathers,
            self.arenas,
            tuple(tuple(row.items()) for row in self.allocations),
            self.uploads,
            self.writes,
            self.placement,
            self.counts,
            self.input_dependencies,
            self.deferred_input,
        )

    def __post_init__(self):
        self.original = self._signature()

    @property
    def images(self):
        return (self.uploads.image,)

    def validate(self):
        if self._signature() != self.original:
            raise ValueError("Q changed its original physical arguments or gather order")
        self.uploads.verify()
        storage.preflight(self.worker, self.writes)
        for plan in self.gathers:
            plan.validate()

    @property
    def query_receivers(self):
        return self.inputs["plan"].li_receivers


def _placement(inputs):
    cores = inputs.get("resident_cores", max(8, core_count(inputs)))
    owners = validate_residents(cores, inputs.get("scope_owners", range(cores)), resident_roles(inputs["plan"]))
    count = cores // 4
    logical_rank = {owner: rank for rank, owner in enumerate(owners)}
    return cores, count, owners, logical_rank


def physical_layout(states):
    projections = [struct.unpack_from("<I", s["header"], 28)[0] for s in states]
    posts = [struct.unpack_from("<I", s["header"], 32)[0] for s in states]
    sizes = {name: max(128, *(len(s[name]) for s in states)) for name in NATIVE_FIELDS}
    capacities = {
        "projection": max(1, *projections) * L.PROJECTION.size,
        **{
            k: sizes[k]
            for k in (
                "header",
                "tasks",
                "source",
                "qb_weights",
                "qb_scales",
                "sine",
                "cosine",
                "records",
                "destination",
            )
        },
        "post": max(1, *posts) * L.POST.size,
        "hadamard": sizes["hadamard"],
    }
    offsets = {}
    extent = 0
    for name, size in capacities.items():
        offsets[name] = extent
        extent += (size + 63) // 64 * 64
    return capacities, offsets, extent


def _align_receivers(inputs, source, rows, owners):
    """Assign uniform complete-K jobs by QR bytes and local half-head delivery."""
    p = inputs["plan"]
    jobs = p.qb_tasks
    ids = [j.core for j in jobs]
    if not jobs or len(set(ids)) != len(ids):
        return inputs, rows
    widths = {j.channels[1] - j.channels[0] for j in jobs}
    if len(widths) != 1 or any(j.rows != (0, p.query_count) for j in jobs):
        return inputs, rows
    width = next(iter(widths))
    sites = [placement_of(slot, len(owners)) for slot in owners]
    available = {}
    for shard in source["shards"]:
        e = shard["payload"]
        key = e.child, e.core
        available[key] = available.get(key, 0) + e.nbytes + shard["scale"].nbytes
    if inputs.get("auxiliary_routes", True):
        # Observable source and destination images keep their logical owners.
        result = [list(row) for row in rows]
        for c, row in enumerate(rows):
            active = [b for i, (child, b) in enumerate(sites) if child == c and i in ids]
            if not active:
                continue
            ordered = sorted(range(len(row)), key=lambda b: (-available.get((c, row[b]), 0), b not in active, b))
            wanted = ordered[: len(active)]
            for old, new in zip(
                (b for b in active if b not in wanted), (b for b in wanted if b not in active), strict=True
            ):
                result[c][old], result[c][new] = row[new], row[old]
        return inputs, tuple(tuple(row) for row in result)

    def score(i):
        child, block = sites[i]
        local = available.get((child, rows[child][block]), 0)
        local += 2 * width * sum(i in group for group in p.li_receivers)
        return (-local, i not in ids, i)

    selected = sorted(range(len(owners)), key=score)[: len(jobs)]
    new = iter(i for i in selected if i not in ids)
    jobs = tuple(j if j.core in selected else replace(j, core=next(new)) for j in jobs)
    return dict(inputs, plan=replace(p, qb_tasks=jobs).validate()), rows


def _projected_offset(inputs, t, channel):
    # The publicly observed route image is dense. The in-place collective uses a padded row.
    stride = inputs["plan"].q_width if inputs.get("auxiliary_routes", True) else 64 * 128
    return inputs["phase_stride"] + 64 + 2 * (t * stride + channel)


def _controls(inputs, state, offsets):
    plan = inputs["plan"]
    projection_count, post_count = struct.unpack_from("<2I", state["header"], 28)
    if not inputs["mode"]:
        return b"", b""
    tasks = tuple(struct.iter_unpack("<4I", state["tasks"]))
    projected = []
    for j, (begin, end, channel, _) in enumerate(tasks[:projection_count]):
        rows = [
            offsets["source"] + _projected_offset(inputs, t, channel) if begin <= t < end else L.ABSENT
            for t in range(8)
        ]
        projected.append(
            L.projection(
                projection_count,
                plan.qr_width,
                channel,
                offsets["qb_weights"] + j * 64 * plan.qr_width,
                offsets["qb_scales"] + j * 64 * (plan.qr_width // 32),
                offsets["sine"],
                offsets["cosine"],
                rows,
            )
        )
    posts = [
        L.post(
            post_count,
            plan.heads,
            inputs["quant_mode"],
            t * 64 * 128 * 2,
            64 + t * plan.heads * 68,
            offsets["hadamard"] - offsets["post"],
            L.ABSENT,
            0,
            inputs["sine"][8, 0],
        )
        for t, _, _, _ in tasks[projection_count:]
    ]
    return b"".join(projected), b"".join(posts)


def _arguments(inputs, cores, rows, logical_rank, arenas, fields, offsets, kernel_id):
    p = inputs["plan"]
    projection = [[] for _ in range(4)]
    post = [[] for _ in range(4)]
    for child in range(4):
        for block, core in enumerate(rows[child]):
            rank = logical_rank[owner_at(child, block, cores)]
            query = fields[rank, "destination"]
            codes = query.slice(64, 8 * p.qr_width)
            scales = query.slice(64 + 64 * p.qr_width, 8 * p.qr_width // 32)
            projection[child].append(
                (
                    core,
                    arenas[rank].slice(0, offsets["records"]).tensor(),
                    codes.tensor(shapes=(8, p.qr_width)),
                    scales.tensor(shapes=(8, p.qr_width // 32)),
                )
            )
            source = query if inputs.get("auxiliary_routes", True) else fields[rank, "source"]
            rope = source.slice(inputs["phase_stride"] + 64, p.query_count * 64 * 128 * 2)
            config = arenas[rank].slice(offsets["post"], arenas[rank].nbytes - offsets["post"])
            post[child].append((core, fields[rank, "records"].tensor(), rope.tensor(), config.tensor()))
    return L.arguments((projection, post), kernel_id)


def _projection_writes(inputs, fields):
    if not inputs["mode"]:
        return
    plan = inputs["plan"]
    for task in plan.qb_tasks:
        begin, end = task.channels
        for row in range(*task.rows):
            offset = _projected_offset(inputs, row, begin)
            endpoint = fields[task.core, "source"].slice(offset, 2 * (end - begin))
            yield storage.region("Q projection", endpoint.address, endpoint.nbytes)
    size = plan.heads * 68
    for row, receivers in enumerate(plan.li_receivers):
        for rank in receivers:
            endpoint = fields[rank, "records"].slice(64 + row * size, size)
            yield storage.region("Q records", endpoint.address, endpoint.nbytes)


def prepare(worker, inputs, *, memories, device_ids, global_offset, arena_offset, placement, binding_type=Binding):  # noqa: PLR0912
    if inputs["quant_mode"] not in (0, 1, 2):
        raise ValueError("unknown Q quantization profile")
    raw_source = inputs.get("qr_source")
    if "qr_source" in inputs and not isinstance(raw_source, dict):
        raise ValueError("Q requires an explicit QR source")
    kernel_id = inputs.get("kernel_id", 0)
    if type(kernel_id) is not int or not 0 <= kernel_id <= 0xFFFFFFFF:
        raise ValueError("invalid frontend kernel ID")
    gather_kernel_id = inputs.get("gather_kernel_id", 1)
    if type(gather_kernel_id) is not int or not 0 <= gather_kernel_id <= 0xFFFFFFFF:
        raise ValueError("invalid gather kernel ID")
    if raw_source is not None and isinstance(raw_source.get("ready_after_task"), RunHandle):
        raw_source["ready_after_task"].wait()
    devices = tuple(device_ids)
    memories = tuple(memories or (worker.device_memory(worker_id=c) for c in range(4)))
    cores, count, owners, logical_rank = _placement(inputs)
    rows = core_lists(placement, count)
    qr_source = None
    if raw_source is not None:
        if inputs["plan"].qr_width != 1280 or inputs["mode"] != 1:
            raise ValueError("QR input requires arithmetic mode and width1280")
        qr_source = validate_source(
            memories, raw_source, inputs["plan"].query_count, members=range(cores), device_ids=devices
        )
        if placement is None:
            inputs, rows = _align_receivers(inputs, qr_source, rows, owners)
    if type(arena_offset) is not int or arena_offset < 0 or arena_offset % 64:
        raise ValueError("Q private arena offset must be nonnegative and 64-byte aligned")
    occupied = {}
    for _owner, endpoint in () if qr_source is None else qr_source["allocations"]:
        window = memories[endpoint.child].get_base_addr(coreid=endpoint.core)
        start = endpoint.address.base - window.base
        occupied.setdefault((endpoint.child, endpoint.core), []).append((start, start + endpoint.nbytes))
    states = pack_initial_states(inputs, cores)
    in_place = not inputs.get("auxiliary_routes", True)
    if in_place:
        p = inputs["plan"]
        for state in states:
            start = inputs["phase_stride"] + 64
            state["source"] = state["source"][:start] + bytes(p.query_count * 64 * 128 * 2)
            state["destination"] = state["destination"][: 64 + 64 * p.qr_width + 8 * (p.qr_width // 32)]
    sizes, offsets, extent = physical_layout(states)
    fields = {}
    arenas = []
    locations = []
    allocations = []
    uploads = Uploads(worker, memories, devices)
    for rank, initial in enumerate(states):
        owner = owners[rank]
        child, block = placement_of(owner, cores)
        core = rows[child][block]
        locations.append((child, core, devices[child]))
        start = arena_offset
        for left, right in sorted(occupied.get((child, core), ())):
            if start + extent <= left:
                break
            if start < right and left < start + extent:
                start = (right + 63) // 64 * 64
        base = memories[child].get_base_addr(coreid=core) + start
        allocations.append(
            dict(
                owner=rank,
                child=child,
                core=core,
                device=devices[child],
                address=base.base,
                bytes=extent,
            )
        )
        payload = bytearray(extent)
        for name in NATIVE_FIELDS:
            raw = initial.get(name, b"")
            payload[offsets[name] : offsets[name] + len(raw)] = raw
            fields[rank, name] = Endpoint(base + offsets[name], sizes[name], child, core, devices[child])
        projection, post = _controls(inputs, initial, offsets)
        payload[: len(projection)] = projection
        payload[offsets["post"] : offsets["post"] + len(post)] = post
        uploads.add(exchange.upload, base, bytes(payload))
        arenas.append(Endpoint(base, extent, child, core, devices[child]))
    arguments = (
        _arguments(inputs, cores, rows, logical_rank, arenas, fields, offsets, kernel_id) if inputs["mode"] else ()
    )
    gathers = []
    members = tuple(range(cores))
    ranks = {owner: rank for rank, owner in enumerate(members)}
    for phase, plan in enumerate(inputs["plan"].exchanges()):
        if phase >= 2 and not inputs.get("auxiliary_routes", True):
            break
        if phase == 0 and qr_source is not None:
            receivers = tuple(dict.fromkeys(task.core for task in inputs["plan"].qb_tasks))
            transfer_lists = input_transfers(qr_source, receivers, cores, 64, 64 + 64 * 1280)
            regions = []
            for shard in qr_source["shards"]:
                regions.extend(
                    (
                        Region(ranks[shard["owner"]], shard["payload_offset"], shard["payload"]),
                        Region(ranks[shard["owner"]], shard["scale_offset"], shard["scale"]),
                    )
                )
            gather = exchange.prepare_regions(
                worker,
                regions,
                [
                    (
                        ranks[owner],
                        fields[owner, "source"],
                        fields[owner, "destination"],
                        [(ranks[source], a, b, size) for source, a, b, size in transfer_lists[owner]],
                    )
                    for owner in members
                ],
                memories,
                members=cores,
                device_ids=devices,
                global_offset=global_offset,
                local_barriers=True,
                kernel_id=gather_kernel_id,
                _pending=uploads,
            )
            global_offset = gather.next_global_offset
            gathers.append(gather)
            continue
        by_receiver = {rank: [] for rank in range(cores)}
        shared = phase == 1 and in_place
        destination = "source" if shared else "destination"
        for segment in plan.segments:
            if not segment.count or (shared and segment.source == segment.receiver):
                continue
            for logical, physical, size in landing_spans(
                inputs["plan"], phase, segment.destination_offset, segment.count
            ):
                by_receiver[segment.receiver].append(
                    (
                        ranks[segment.source],
                        phase * inputs["phase_stride"]
                        + 64
                        + (physical if shared else segment.source_offset + logical - segment.destination_offset),
                        phase * inputs["phase_stride"] + 64 + physical,
                        size,
                    )
                )
        # The four phases share a guarded arena. Publish only the live slices of this phase.
        slices = {(src, start, n) for spans in by_receiver.values() for src, start, _, n in spans}
        regions = [Region(src, start, fields[src, "source"].slice(start, n)) for src, start, n in sorted(slices)]
        if shared and not regions:
            # Every required half-head was written directly at its sole receiver.
            continue
        gather = exchange.prepare_regions(
            worker,
            regions,
            [
                (ranks[owner], fields[owner, "source"], fields[owner, destination], by_receiver[owner])
                for owner in members
            ],
            memories,
            members=cores,
            device_ids=devices,
            global_offset=global_offset,
            local_barriers=True,
            kernel_id=gather_kernel_id,
            _pending=uploads,
        )
        global_offset = gather.next_global_offset
        gathers.append(gather)
    ready = () if qr_source is None else (qr_source["ready_after_task"],)
    dependencies = tuple(handle for handle in ready if isinstance(handle, TaskHandle))
    deferred = any(type(handle) is int for handle in ready)
    if qr_source is not None and isinstance(qr_source["ready_after_task"], RunHandle):
        uploads.borrow(r.endpoint for r in gathers[0].region_binding.regions)
    writes = tuple(_projection_writes(inputs, fields))
    uploads.overwrite(writes)
    for gather in gathers:
        uploads.overwrite(gather.writes)
    return binding_type(
        worker,
        tuple(arguments),
        fields,
        tuple(gathers),
        (count,) * 4 if arguments else (),
        tuple(locations),
        global_offset,
        inputs,
        qr_source,
        dependencies,
        deferred,
        tuple(allocations),
        tuple(arenas),
        uploads,
        writes,
    )


@dataclass
class Projection:
    arguments: tuple
    allocations: tuple
    frames: dict
    tables: dict
    inputs: tuple
    endpoints: dict
    operands: dict
    cleanup: object


def _operand(batch, ep, *, shapes=None, dtype=DataType.UINT8):
    return batch.view(ep.tensor(shapes=shapes, dtype=dtype), child=ep.child, core=ep.core, address=ep.address)


def prepare_rows(batch, inputs, *, device_ids, qr, active, weights):
    """Reserve the shared producer/consumer fields selected by the real QR and Scan roles."""
    devices = tuple(device_ids)
    memories = require_die(batch.worker, devices)
    mode = inputs["quant_mode"]
    transform = mode != 2
    ranks = {(x.child, x.core): i for i, (x, _) in enumerate(qr)}
    if len(qr) != len(ranks) or len(qr) != 64:
        raise ValueError("Q requires exactly 64 physical QR receivers")
    sites = {site: key for key, site in active.items()}
    if len(sites) != len(active):
        raise ValueError("Q needs a different Core for each active Scan record")
    tokens = sorted({key[0] for key in active})
    result = weights.weight
    home = (result.child, result.core)
    frames = {
        p: L.Frame(ranks.get(p), sites.get(p), tokens, local_weight=p == home, transform=transform)
        for p in sorted(ranks.keys() | sites.keys())
    }
    rows = [[k for c, k in frames if c == child] for child in range(4)]
    sizes = [[frames[child, k].extent for k in row] for child, row in enumerate(rows)]
    allocations, cleanup = allocate_frames(batch, memories, rows, sizes)
    for c, row in enumerate(rows):
        for k, address in zip(row, allocations[c], strict=True):
            f = frames[c, k]
            f.arena = Endpoint(address, f.extent, c, k, devices[c])
            for name in ("other", "rope", "record", "weight_row"):
                if name in f.offsets:
                    batch.runtime_write(_operand(batch, f.endpoint(name)))

    def write(frame, name, payload):
        batch.write(_operand(batch, frame.endpoint(name)), payload)

    projecting = [[] for _ in devices]
    halves = []
    for j, (x, sx) in enumerate(qr):
        f = frames[x.child, x.core]
        halves.append(f)
        write(f, "qb_ctl", f.projection_control())
        write(f, "weight", inputs["weight_payload"][64 * j : 64 * (j + 1)].tobytes())
        write(f, "scales", inputs["weight_scales"][64 * j : 64 * (j + 1)].tobytes())
        if j % 2:
            for name in ("sine", "cosine"):
                write(f, name, inputs[name][:16].tobytes())
        projecting[x.child].append((x.core, f.arena.slice(0, f.qb_extent).tensor(), x.tensor, sx.tensor))

    tables = {}
    endpoints = {"scan_q": {}, "scan_weights": {}}
    operands = {key: {} for key in endpoints}
    post = [[] for _ in devices]
    for key, (c, k) in sorted(active.items()):
        t, _ = key
        f = frames[c, k]
        peers = [src.half(t) for src in halves if src is not f]
        w = result.slice(t * 64, 64)
        if (c, k) != home:
            peers.append(w)
            w = f.endpoint("weight_row")
        record = f.endpoint("record")
        endpoints["scan_q"][key] = record
        endpoints["scan_weights"][key] = w
        operands["scan_q"][key] = _operand(batch, record, shapes=(1, 2176))
        operands["scan_weights"][key] = _operand(batch, w, shapes=(1, 32), dtype=DataType.BFLOAT16)
        for views in operands.values():
            batch.retain(views[key])
        write(f, "post_ctl", f.post_control(mode, inputs["sine"][8, 0]))
        if transform:
            batch.zero(_operand(batch, f.endpoint("rope_tail")))
            write(f, "hadamard", inputs["hadamard_transpose"].tobytes())
        target = f.endpoint("inputs")
        tables[key] = (target, tuple(peers))
        table = prepare_sram_peers(
            batch, name="Q post", sources=[_operand(batch, e) for e in peers], targets=[_operand(batch, target)]
        )
        ctl = f.arena.slice(f.offsets["post_ctl"], L.POST.size + f.sizes.get("hadamard", 0))
        payload = f.arena.slice(f.payload_start, f.payload_size)
        post[c].append((k, payload.tensor(), table.endpoints[0], ctl.tensor()))
    arguments = L.arguments((projecting, post), inputs["kernel_id"])
    return Projection(
        arguments, tuple(f.arena for f in frames.values()), frames, tables, tuple(qr), endpoints, operands, cleanup
    )
