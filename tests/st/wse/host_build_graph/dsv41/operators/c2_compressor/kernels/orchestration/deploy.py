# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind the complete C2 projection and its local or distributed output receivers."""

from dataclasses import dataclass, field

import numpy as np
from simpler.task_interface import DataType, TaskArgs, TensorArgType
from simpler.worker import RunHandle
from simpler.wse import SramBinding, SramOperand

from .....common import fixed_global_regions as storage
from .....common import host_binding, peer_binding
from .....common.c1_cache import cache_slots, main_updates
from .....common.deployment import allocate_frames, pack_core_list, place_blocks, require_die
from .....common.exchange.native import upload
from .....common.host_binding import encode_bf16, resident_dependencies
from .....common.tensor_transfer import Endpoint
from ....hc_qa.kernels.orchestration.norm import NormPublication
from . import layout as L

BLOCKS = 20
SCALARS = 23
DIRECT_SCALARS = SCALARS + 1 + BLOCKS


def _activation(source, worker, batch):
    if isinstance(source, tuple) and source and isinstance(source[0], SramOperand):
        if batch is None or len(source) != 80:
            raise ValueError("pending norm must belong to this SRAM batch")
        for v in source:
            if (
                v.address is None
                or not v.contiguous
                or tuple(v.tensor.shapes) != (8, 64)
                or v.tensor.dtype != DataType.BFLOAT16.value
            ):
                raise ValueError("requires eighty native BF16 [8,64] shards")
            batch.retain(v)
        return tuple((Endpoint(v.address, 1024, v.child, v.core, v.device), 128) for v in source)
    if isinstance(source, dict):
        publication = source.get("publication")
        if not isinstance(publication, NormPublication):
            raise ValueError("resident C2 requires an actual HC norm publication")
        return publication.inputs(worker, source)
    if np.asarray(source).shape != (8, 5120):
        raise ValueError("activation requires [8,5120]")
    return ()


def _positions(members, rows):
    if len(members) != 80 or len(set(members)) != 80 or any(type(i) is not int or not 0 <= i < 120 for i in members):
        raise ValueError("requires eighty distinct source logical owners")
    sites = place_blocks(((owner % 4, owner // 4) for owner in members), rows)
    ranks = tuple(tuple(i for i, (c, _) in enumerate(sites) if c == child) for child in range(4))
    if any(len(row) != BLOCKS for row in ranks):
        raise ValueError("source placement requires twenty participants per Device")
    return sites, ranks


def _plan_role(role, site, rank, activations, *, odd, main, targets):
    f = L.Frame(role)
    pool = role.pool != L.MISSING
    f.reserve("table", 3200 if role.reducer != L.MISSING else 0)
    f.reserve("routes", len(role.routes))
    if pool:
        f.reserve("gamma", 2048)
        if role.pool == 0 and odd:
            f.reserve("carry", 4096)
            f.reserve("next_carry", 4096 if len(activations) > 1 else 0)
        if main:
            f.reserve("rotation", 256 * len(activations))
            f.reserve("rotated", 128)
        f.reserve("normalized", 896)
    if role.latent != L.MISSING:
        f.reserve("latent_table", 40 * (4 - int(pool)))
        if not targets:
            f.reserve("latent", 1024)
    gathers = 0
    for n, parts in enumerate(activations):
        if parts:
            src, stride = parts[rank]
            if (src.child, src.core) != site or stride != 128:
                gathers |= 1 << n
    if gathers:
        f.reserve("scratch", 1024)
    for n, parts in enumerate(activations):
        if not parts:
            f.reserve(f"x{n}", 1024)
        elif gathers & (1 << n):
            f.reserve(f"source{n}", 8 * 40)
    return f, gathers


def _frames(worker, memories, devices, sites, ranks, plans, batch, offset, activations):
    rows = tuple(tuple(sites[r][1] for r in row) for row in ranks)
    if batch is not None:
        sizes = tuple(tuple(plans[r][0].size for r in row) for row in ranks)
        allocated, _ = allocate_frames(batch, memories, rows, sizes)
    else:
        if type(offset) is not int or offset < 0 or offset % 64:
            raise ValueError("compressor arena offset must be nonnegative and 64-byte aligned")
        allocated = tuple(
            tuple(memories[c].get_base_addr(coreid=k) + offset for k in row) for c, row in enumerate(rows)
        )
    frames = [None] * 80
    for c, row in enumerate(ranks):
        for r, address in zip(row, allocated[c], strict=True):
            frames[r] = Endpoint(address, plans[r][0].size, c, sites[r][1], devices[c])
    host_binding.validate(
        memories,
        devices,
        live=[(f"batch_{b}.hidden_{r}", e) for b, act in enumerate(activations) for r, (e, _) in enumerate(act)],
        writes=[(f"arena_{r}", e) for r, e in enumerate(frames)],
    )
    storage.preflight(worker, (storage.region("compressor arena", e.address, e.nbytes) for e in frames), disjoint=True)
    return tuple(frames)


def _residency(worker, devices, owners, endpoints, *, latent, completion):
    return dict(
        worker=worker,
        memory="sram",
        device_ids=devices,
        owners=tuple(owners),
        endpoints=dict(zip(owners, endpoints, strict=True)),
        addresses={o: e.address for o, e in zip(owners, endpoints, strict=True)},
        shape=(4 if latent else 2, 64),
        dtype="bf16" if latent else "fp32",
        nbytes=endpoints[0].nbytes,
        completion=completion,
    )


def _writer_mask(roles, ranks, main):
    return sum((1 << i) for i, r in enumerate(ranks) if main and roles[r].pool != L.MISSING)


@dataclass(frozen=True, eq=False)
class Publication:
    """One ordered output of the confirmed standalone producer."""

    producer: object
    field: str
    completion: RunHandle
    generation: storage.Image
    owners: tuple
    endpoints: tuple

    def require(self, worker, field, source):
        self.generation.require(worker, 1)
        producer = self.producer
        if (
            producer.worker is not worker
            or producer._output_run is None
            or producer._output_run[0] is not self.completion
            or producer.metadata.get("completion") is not self.completion
            or producer._output_run[1][field] is not self.generation
            or self.field != field
            or source.get("completion") is not self.completion
            or not self.completion.finalized
            or tuple(source["device_ids"]) != producer.device_ids
            or tuple(source["owners"]) != self.owners
            or set(source.get("addresses", ())) != set(self.owners)
        ):
            raise ValueError("C2 publication differs from its producer, completion or ordered owners")
        for rank, (owner, e) in enumerate(zip(self.owners, self.endpoints, strict=True)):
            if (
                source["endpoints"][owner] is not e
                or source["addresses"][owner] is not e.address
                or producer.fields[rank, field] is not e
                or self.generation.regions[rank] != storage.region(field, e.address, 512)
            ):
                raise ValueError("C2 publication changed its ordered SRAM endpoints")


@dataclass
class Binding:
    worker: object
    batch: object
    device_ids: tuple
    placement: tuple
    ranks: tuple
    roles: tuple
    frames: tuple
    fields: dict
    options: dict
    arguments: tuple
    writer_masks: tuple
    indirect: tuple
    source_bindings: tuple
    cache: object
    pool_updates: tuple
    uploads: object
    writes: tuple
    norm_publications: tuple = ()
    metadata: dict = field(default_factory=dict)
    original: tuple = field(init=False, repr=False)
    _output_run: tuple | None = field(init=False, default=None, repr=False)

    def _signature(self):
        return (
            self.worker,
            self.batch,
            self.device_ids,
            self.placement,
            self.ranks,
            self.roles,
            self.frames,
            tuple(self.fields.items()),
            tuple(self.options.items()),
            tuple(storage.arguments(t) for t in self.arguments),
            tuple((c, storage.arguments(t)) for c, t in self.indirect),
            self.writer_masks,
            self.source_bindings,
            self.norm_publications,
            id(self.cache),
            self._pool_signature(),
            id(self.uploads),
            self.pool_updates,
            self.writes,
        )

    def _pool_signature(self):
        if self.cache is None:
            return ()
        pool = self.cache["pool"]
        return (
            id(pool),
            tuple(pool["owners"]),
            tuple(pool["owner_placement"].items()),
            tuple(pool["addresses"].items()),
            tuple(pool["tensors"].items()),
            tuple(pool["home_tensors"]),
            tuple(pool["shape"]),
            pool["dtype"],
            pool["nbytes"],
            pool["global_offset"],
        )

    def _validate_sources(self):
        for c, (args, ranks) in enumerate(zip(self.arguments, self.ranks, strict=True)):
            mask = _writer_mask(self.roles, ranks, self.options["main"])
            last = args.scalar(SCALARS - 1)
            if (
                (last >> 16) != mask
                or mask != self.writer_masks[c]
                or last & 0xC000
                or (args.scalar(SCALARS - 2) | args.scalar(SCALARS - 3)) >> 63
            ):
                raise ValueError("invalid C2 writer mask or reserved rank bits")
        if self._signature() != self.original:
            raise ValueError("compressor changed its prepared operands")
        if self.uploads is not None:
            self.uploads.verify()
        for publication in self.norm_publications:
            publication.require(self.worker)
        if self.cache is not None:
            expected = main_updates(
                self.worker,
                self.cache,
                self.device_ids,
                self.options["start"] // 2,
                4 * self.options["batches"],
                batch=self.batch,
            )
            if expected != self.pool_updates:
                raise ValueError("compressor pool publication changed after preparation")

    def validate(self):
        self._validate_sources()
        if self.uploads is not None:
            storage.preflight(self.worker, self.writes)

    def _require_outputs(self, completion):
        if completion is None or completion is not self.metadata.get("completion"):
            raise ValueError("C2 requires its actual producing completion")
        if self.uploads is not None:
            if (
                self._output_run is None
                or completion is not self._output_run[0]
                or not isinstance(completion, RunHandle)
            ):
                raise ValueError("C2 requires its actual producing completion")
            completion.wait()
            self._validate_sources()
            for image in self._output_run[1].values():
                image.require(self.worker, 1)

    def output_bindings(self):
        if self.uploads is not None:
            self._require_outputs(self.metadata.get("completion"))
        return {
            name: [(self.fields[i, field].address, 512) for i in range(8)]
            for name, field in (("c2_state", "state"), ("latent_k64", "latent"))
        }

    def _output(self, field, completion, owners):
        eps = tuple(self.fields[i, field] for i in range(8))
        latent = field == "latent"
        value = _residency(self.worker, self.device_ids, owners, eps, latent=latent, completion=completion)
        if latent:
            value["backing_bytes"] = eps[0].nbytes
        if self.uploads is not None:
            value["publication"] = Publication(self, field, completion, self._output_run[1][field], owners, eps)
        return value

    def output(self, field, completion):
        if self.uploads is not None:
            self._require_outputs(completion)
        return self._output(field, completion, self.options["owners"])

    def resident_outputs(self, completion, *, latent_owners=None):
        self._require_outputs(completion)
        owners = self.options["owners"]
        if latent_owners is not None:
            if not isinstance(latent_owners, (tuple, list, range)):
                raise ValueError("C2 publication requires ordered logical owners")
            labels = tuple(latent_owners)
            if (
                self.uploads is None
                or len(labels) != 8
                or len(set(labels)) != 8
                or any(type(o) is not int or not 0 <= o < 120 for o in labels)
            ):
                raise ValueError("C2 publication requires eight ordered logical owners")
        else:
            labels = owners
        return dict(
            latent_k64=self._output("latent", completion, labels), c2_state=self._output("state", completion, owners)
        )


def _arguments(binding, operands, targets, group):
    tasks = []
    indirect = []
    masks = []
    rows = [pack_core_list(binding.placement[r][1] for r in row) for row in binding.ranks]
    for child, ranks in enumerate(binding.ranks):
        task = TaskArgs()
        held = TaskArgs()
        masks.append(_writer_mask(binding.roles, ranks, binding.options["main"]))
        for r in ranks:
            frame = binding.frames[r]
            end = min(
                (
                    binding.fields[r, name].address.base - frame.address.base
                    for name in ("x0", "x1", "source0", "source1")
                    if (r, name) in binding.fields
                ),
                default=frame.nbytes,
            )
            task.add_tensor(frame.slice(0, end).tensor(), TensorArgType.INOUT)
            task.add_tensor(operands[0, r], TensorArgType.INPUT)
        if targets and not child:
            for target in targets:
                task.add_tensor(target.tensor, TensorArgType.INOUT)
            task.add_tensor(binding.cache["pool"]["home_tensors"][0], TensorArgType.INOUT)
        packed = [0, 0, masks[-1] << 16]
        for i, r in enumerate(ranks):
            packed[i // 9] |= r << (7 * (i % 9))
        for scalar in (
            child,
            group,
            binding.options["start"],
            binding.options["batches"],
            *binding.device_ids,
            *(word for row in rows for word in row),
            *packed,
        ):
            task.add_scalar(scalar)
        if not targets:
            home = 0
            if masks[-1]:
                tensor = binding.cache["pool"]["home_tensors"][child]
                home = storage.native_span(tensor)[0]
                held.add_tensor(tensor, TensorArgType.INOUT)
            task.add_scalar(home)
            for r in ranks:
                following = operands.get((1, r))
                if following is not None:
                    held.add_tensor(following, TensorArgType.INPUT)
                task.add_scalar(0 if following is None else storage.native_span(following)[0])
            for n, parts in enumerate(binding.source_bindings):
                for r, (e, _) in enumerate(parts):
                    if e.child == child and (r, f"source{n}") in binding.fields:
                        held.add_tensor(e.tensor(), TensorArgType.INPUT)
            if held.tensor_count():
                indirect.append((child, held))
        tasks.append(task)
    binding.arguments = tuple(tasks)
    binding.indirect = tuple(indirect)
    binding.writer_masks = tuple(masks)


def _bind_rank(binding, inputs, sources, rotation, slots, r, plan, gathers, write, table):
    fields, role = binding.fields, plan.role
    operands = {}
    selected = [0, 0]
    if role.pool != L.MISSING:
        write(fields[r, "gamma"], np.asarray(inputs["gamma"], "<f4").reshape(512).tobytes())
        if (r, "carry") in fields:
            write(fields[r, "carry"], np.asarray(inputs["state"], "<f4").reshape(2, 512).tobytes())
        if rotation is not None:
            write(fields[r, "rotation"], rotation[role.pool :: 4].tobytes())
            for b, pos in enumerate(slots[role.pool :: 4]):
                selected[b] = int(pos)
    write(fields[r, "header"], plan.header(selected, gathers))
    if role.routes:
        write(fields[r, "routes"], role.routes)
    for name in ("wk", "wg"):
        write(fields[r, name], encode_bf16(np.asarray(inputs[name])[:, r * 64 : (r + 1) * 64].T))
    for n, source in enumerate(sources):
        parts = binding.source_bindings[n]
        if not parts:
            e = fields[r, f"x{n}"]
            write(e, encode_bf16(np.asarray(source)[:, r * 64 : (r + 1) * 64]))
        else:
            e, stride = parts[r]
            if gathers & (1 << n):
                dst = fields[r, f"source{n}"]
                table("C2 hidden", [e.slice(row * stride, 128) for row in range(8)], (dst,))
                operands[n, r] = dst.tensor()
                continue
        operands[n, r] = (
            source[r].tensor if binding.batch is not None else e.tensor(shapes=(8, 64), dtype=DataType.BFLOAT16)
        )
    return operands


def _populate(binding, plans, inputs, sources, targets, rotation, slots):
    batch, uploads, fields = binding.batch, binding.uploads, binding.fields
    writes = []
    operands = {}

    def view(e):
        return batch.view(e.tensor(), child=e.child, core=e.core, address=e.address)

    def write(e, data):
        if len(data) != e.nbytes:
            raise ValueError("C2 field does not match its physical extent")
        if batch is not None:
            batch.write(view(e), data)
        else:
            uploads.add(upload, e.address, data)

    def table(name, src, dst):
        if batch is not None:
            peer_binding.prepare_sram_peers(
                batch, name=name, sources=tuple(view(e) for e in src), targets=tuple(view(e) for e in dst)
            )
        else:
            for child in {e.child for e in dst}:
                memory = binding.worker.device_memory(worker_id=child)
                if not all(peer_binding.sram_visible(memory, source) for source in src):
                    raise ValueError("C2 source SRAM is outside the admitted physical domain")
            payload = b"".join(
                peer_binding._encode_endpoint(e.address.base, e.nbytes, e.device_id, e.core) for e in src
            )
            for e in dst:
                write(e, payload)

    for r, ((plan, gathers), frame) in enumerate(zip(plans, binding.frames, strict=True)):
        for name, (at, size) in plan.fields.items():
            fields[r, name] = frame.slice(at, size)
        role = plan.role
        if role.state != L.MISSING:
            fields[role.state, "state"] = frame.slice(role.state_offset(binding.options["start"] & 1), 512)
        if targets and role.latent != L.MISSING:
            v = targets[role.latent]
            fields[role.latent, "latent"] = Endpoint(v.address, v.nbytes, v.child, v.core, v.device)
        for name in ("kg", "next_carry", "rotated", "normalized", "scratch", "latent"):
            if name not in plan.fields:
                continue
            e = fields[r, name]
            if name == "latent":
                e = e.slice(0, 512)
            writes.append(storage.region(name, e.address, e.nbytes))
            if batch is not None:
                batch.runtime_write(view(e))
        operands.update(_bind_rank(binding, inputs, sources, rotation, slots, r, plan, gathers, write, table))
    table("C2 partial", [fields[i, "kg"] for i in range(80)], [ep for (_, n), ep in fields.items() if n == "table"])
    pools = sorted((role.pool, r) for r, role in enumerate(binding.roles) if role.pool != L.MISSING)
    for r, role in enumerate(binding.roles):
        if role.latent == L.MISSING:
            continue
        src = []
        for _, producer in pools:
            if producer != r:
                ordinal = role.latent - int(role.latent > binding.roles[producer].latent)
                src.append(fields[producer, "normalized"].slice(128 * ordinal, 128))
        table("C2 latent", src, (fields[r, "latent_table"],))
    binding.writes = tuple(writes)
    return operands


def _validate_projection(inputs, sources, devices, batch, targets):
    start = inputs["start"]
    if inputs.get("ratio", 2) != 2:
        raise ValueError("C2 projection requires ratio=2")
    if type(start) is not int or not 0 <= start <= 131072 - 8 * len(sources):
        raise ValueError("invalid C2 cache range")
    if (batch is None) != (not targets) or (targets and (len(targets) != 8 or len(sources) != 1)):
        raise ValueError("expected one batch with eight K input receivers")
    for r, v in enumerate(targets):
        if (
            (v.child, v.core, v.device, v.nbytes) != (0, r, devices[0], 512)
            or v.address is None
            or not v.contiguous
            or tuple(v.tensor.shapes) != (4, 64)
            or v.tensor.dtype != DataType.BFLOAT16.value
        ):
            raise ValueError("invalid K64 destination")
        batch.retain(v)
    if batch is not None and not (
        isinstance(sources[0], tuple)
        and sources[0]
        and isinstance(sources[0][0], SramOperand)
        and inputs.get("main_cache") is not None
    ):
        raise ValueError("L2 C2 requires the pending HC shards and main cache")
    if np.asarray(inputs["gamma"]).shape != (512,) or (start & 1 and np.asarray(inputs["state"]).shape != (2, 512)):
        raise ValueError("C2 projection requires gamma[512] and carry[2,512]")
    for name in ("wk", "wg"):
        if np.asarray(inputs[name]).shape != (512, 5120):
            raise ValueError("C2 projection requires [512,5120] weights")
    return start


def prepare(
    worker,
    inputs,
    *,
    device_ids=(0, 1, 2, 3),
    placement=None,
    members=None,
    arena_offset=16 * 1024**2,
    targets=(),
    group_id=3,
    binding_type=Binding,
):
    """Plan every field before the outer owner initializes the shared SRAM batch."""
    batch = worker if isinstance(worker, SramBinding) else None
    worker = batch.worker if batch is not None else worker
    devices = tuple(device_ids)
    members = tuple(range(80)) if members is None else tuple(members)
    sites, ranks = _positions(members, placement)
    sources = [inputs["norm"] if "norm" in inputs else inputs["x"]]
    if "following" in inputs:
        sources.append(inputs["following"])
    bindings = tuple(_activation(source, worker, batch) for source in sources)
    dependencies = resident_dependencies(
        {
            str(i): dict(endpoints=bindings[i], completion=src.get("completion"))
            for i, src in enumerate(sources)
            if isinstance(src, dict)
        }
    )
    if dependencies:
        raise ValueError("C2 standalone preparation requires completed resident producers")
    publications = tuple(src["publication"] for src in sources if isinstance(src, dict))
    for publication in publications:
        publication.require(worker)
        if not publication.completion.finalized:
            raise ValueError("HC norm completion not finalized")
    memories = require_die(worker, devices)
    start = _validate_projection(inputs, sources, devices, batch, targets)
    cache = inputs.get("main_cache")
    rotation = None
    pool_updates = slots = ()
    if cache is not None:
        pool = cache["pool"]
        if pool.get("memory") != "global":
            raise ValueError("C2 main pool must bind native external GM")
        rows = 4 * len(sources)
        rotation = np.asarray(inputs["main_rotation"], "<f4")
        if rotation.shape != (rows, 32, 2):
            raise ValueError("main_rotation shape")
        pool_updates = main_updates(worker, cache, devices, start // 2, rows, batch=batch)
        slots = cache_slots(cache["table"], pool["shape"][0], start // 2, rows)
    roles = L.roles(sites, targets, odd=start & 1, batches=len(sources))
    plans = [
        _plan_role(role, sites[i], i, bindings, odd=start & 1, main=cache is not None, targets=targets)
        for i, role in enumerate(roles)
    ]
    frames = _frames(worker, memories, devices, sites, ranks, plans, batch, arena_offset, bindings)
    uploads = peer_binding.Uploads(worker, memories, devices) if batch is None else None
    if uploads is not None:
        for publication in publications:
            uploads.protect(publication.generation)
        for act in bindings:
            uploads.borrow(e for e, _ in act)
        if cache is not None:
            generation = cache["pool"]["generation"]
            uploads.protect(generation)
            if inputs.get("pool_write") is not None:
                inputs["pool_write"].expect(pool_updates)
            storage.preflight(
                worker, pool_updates, permit=inputs.get("pool_write"), update=(generation, generation.revision)
            )
    options = dict(batches=len(sources), owners=members[:8], start=start, main=cache is not None)
    binding = binding_type(
        worker,
        batch,
        devices,
        sites,
        ranks,
        roles,
        frames,
        {},
        options,
        (),
        (),
        (),
        bindings,
        cache,
        pool_updates,
        uploads,
        (),
        norm_publications=publications,
    )
    operands = _populate(binding, plans, inputs, sources, targets, rotation, slots)
    _arguments(binding, operands, targets, group_id)
    binding.original = binding._signature()
    return binding
