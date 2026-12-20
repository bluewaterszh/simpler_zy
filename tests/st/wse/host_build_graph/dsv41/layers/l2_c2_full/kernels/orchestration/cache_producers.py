# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Plan and fence the shared main cache and the ordered split and combined K replicas."""

import logging
from contextlib import ExitStack
from dataclasses import dataclass, field, replace

import numpy as np
from simpler.task_interface import DataType, TaskArgs
from simpler.worker import RunHandle, RunReclamationUnconfirmed

from .....common import c1_cache, indexer_qw
from .....common import fixed_global_regions as storage
from .....common.exchange.native import upload
from .....common.index_cache_binding import index_target_spans
from .....operators.c2_compressor.kernels.orchestration import deploy as compression
from .....operators.hc_qa.kernels.orchestration.layout import FIELDS
from .....operators.k.kernels.orchestration import deploy as key


def _norm(batch, front, devices):
    descriptor = front["outputs"]["norm"]
    hc = front["hc"]
    if (
        front["batch"] is not batch
        or front["worker"] is not batch.worker
        or tuple(descriptor["device_ids"]) != devices
        or descriptor["cores"] != hc["cores"]
    ):
        raise ValueError("C2 needs the current front's normalized rows")
    result = []
    for i in range(80):
        child = i % 4
        core = hc["cores"][child][i // 4]
        address = hc["allocations"][child][core] + FIELDS["norm"][0]
        tensor = descriptor["windows"][child][core]
        if tensor != address.tensor((8, 64), DataType.BFLOAT16):
            raise ValueError("C2 normalized input differs from its actual HC allocation")
        result.append(batch.view(tensor, child=child, core=core, address=address))
    return tuple(result)


def _claim_cache(batch, main, index):
    for cache, fields in ((main, ("pages",)), (index, (*c1_cache.INDEX_LAYOUTS, "split_pages", "combined_pages"))):
        image = storage.Image(batch.worker, _regions(cache, fields), batch=batch)
        for name in fields:
            f = cache[name]
            f["image"] = replace(f["image"], generation=image)
        if "pool" in cache:
            cache["pool"]["generation"] = image


def _regions(cache, fields):
    return tuple(
        storage.region(name, e.address, e.nbytes) for name in fields for e in cache[name]["endpoints"].values()
    )


def _segments(plan, targets=()):
    """Partition each initial image into immutable bytes and the exact first writes of the projection."""
    cuts = {}
    for row in targets:
        for e in row:
            cuts.setdefault((e.child, e.core), []).append((e.address.base, e.nbytes))
    for address, data, view in plan.copies:
        end = address.base + len(data)
        cursor = 0
        for first, size in sorted(cuts.get((view.child, view.core), ())):
            if not address.base <= first < end:
                continue
            pos = first - address.base
            if pos < cursor or pos + size > len(data):
                raise ValueError("K writeback targets overlap or exceed an initial index field")
            if pos > cursor:
                yield address + cursor, data[cursor:pos], view
            cursor = pos + size
        if cursor < len(data):
            yield address + cursor, data[cursor:], view


def _declare(batch, stack, owner, parts, extra=()):
    regions = tuple(storage.region("initial cache bytes", addr, len(data)) for addr, data, _ in parts)
    permit = stack.enter_context(owner.writer((*regions, *extra)))
    storage.preflight(batch.worker, regions, permit=permit, disjoint=True)
    issued = storage.begin_writes(batch.worker, regions, permit=permit)
    for addr, data, v in parts:
        if v.base == addr.base and v.nbytes == len(data):
            target = v
        else:
            target = batch.view(addr.tensor((len(data),), DataType.UINT8), child=v.child, core=v.core, address=addr)
        batch.write(target, data)
    return permit, issued


def _abort(stack, error, worker):
    try:
        stack.__exit__(type(error), error, error.__traceback__)
    except BaseException:
        storage.quarantine(worker)
        logging.getLogger(__name__).exception("Failed C2 writer cleanup requires Worker teardown")


def _cache_signature(cache, names):
    return tuple(
        (id(cache[name]), tuple(cache[name]["pending"].items()), cache[name]["image"].content) for name in names
    )


@dataclass
class CacheProducers:
    batch: object
    sources: object
    compressor: object
    key: object
    main_cache: dict
    index_cache: dict
    state: dict
    arguments: dict
    initial: ExitStack
    copies: tuple
    pool: tuple
    basis: str
    originals: tuple = field(init=False, repr=False)
    planned: tuple = field(init=False, repr=False)
    images: tuple = ()
    revisions: tuple = ()
    active: tuple = ()
    permits: ExitStack = field(default_factory=ExitStack)
    phase: str = "planned"
    run: object = None

    def __post_init__(self):
        self.originals = self._signature()
        self.planned = (
            self.pool,
            self.copies,
            self.main_cache["pool"]["generation"],
            self.index_cache["split_k"]["image"].generation,
        )

    def _signature(self):
        return (
            self.batch,
            self.sources,
            id(self.sources.main),
            id(self.sources.index),
            id(self.compressor),
            id(self.key),
            id(self.main_cache),
            id(self.index_cache),
            tuple((k, tuple(storage.arguments(t) for t in v)) for k, v in self.arguments.items()),
            _cache_signature(self.main_cache, ("pages",)),
            _cache_signature(self.index_cache, (*c1_cache.INDEX_LAYOUTS, "split_pages", "combined_pages")),
            tuple(self.state["endpoints"].items()),
            tuple(self.state["addresses"].items()),
            tuple(self.state["owners"]),
            tuple(self.state["device_ids"]),
            self.state["worker"],
            self.state["shape"],
            self.state["dtype"],
            self.state["nbytes"],
            self.state["memory"],
            self.basis,
        )

    def validate(self):
        if self.phase not in ("planned", "ready", "complete") or self.originals != self._signature():
            raise ValueError("invalid C2 producer or argument generation")
        self.compressor.validate()
        self.key.validate()
        worker = self.batch.worker
        main = self.main_cache["pool"]["generation"]
        index = c1_cache.index_generation(worker, self.index_cache, batch=self.batch)
        if self.phase == "planned" and self.planned != (self.pool, self.copies, main, index):
            raise ValueError("C2 planned cache or its initialization changed")
        if self.state["completion"] is not (self.run if self.phase == "complete" else None):
            raise ValueError("C2 state must belong to this finished invocation")
        if self.images:
            if (main, index) != self.images:
                raise ValueError("C2 cache lost its initialized generation")
            for image, revision in zip(self.images, self.revisions, strict=True):
                image.require(worker, revision)
        if tuple(self.key.targets) != index_target_spans(worker, self.index_cache, self.key.start, 4):
            raise ValueError("K lost the completed replica order")

    def rollback(self):
        if self.phase == "planned":
            self.phase = "aborted"
            _abort(self.initial, RuntimeError("incomplete cache initialization"), self.batch.worker)


def prepare(batch, inputs, *, device_ids, front, projection, sources, cache_offsets, pool_offset, groups=(3, 0)):
    """Join the layer's only SRAM transaction without exposing an incomplete cache as a resident input."""
    devices = tuple(device_ids)
    options = inputs["options"]
    if options["index_ratio"] != 2 or projection["start"] != options["index_start"] or tuple(groups) != (3, 0):
        raise ValueError("L2 cache producers require C2 pooling, the original start and the shared Groups")
    sparse = inputs["attention"]
    sp, cp, wk, gamma, angles, history, scales = inputs["index"]["history"]
    if len(history):
        indexer_qw.require_index_cache_basis(options.get("index_history_basis"), options)
    start = options["index_start"] // 2
    main = c1_cache.plan_main_cache(
        batch.worker,
        sparse["pool"],
        sparse["table"],
        owners=range(4),
        offset=pool_offset,
        page_offset=cache_offsets["main_pages"],
        device_ids=devices,
        owner_placement={i: (0, i) for i in range(4)},
        batch=batch,
    )
    index = c1_cache.plan_index_cache(
        batch.worker,
        sp,
        cp,
        owners=range(8),
        offsets=cache_offsets,
        history=(history, scales),
        device_ids=devices,
        owner_placement={i: (0, i) for i in range(8)},
        batch=batch,
    )
    _claim_cache(batch, main.result, index.result)
    projection_k = sparse.get("index_projection", (wk, gamma, angles))
    kin = key.index_key_arguments(
        projection_k,
        indexer_qw.index_transform_operand(options),
        rows=4,
        quant_mode=indexer_qw.index_quant_mode(options),
    )
    k = key.prepare(
        batch,
        dict(kin, index_cache=index.result, start=start, kernel_id=132, group_id=groups[1], prefix_rows=4),
        device_ids=devices,
        placement=(tuple(range(8)), (), (), ()),
    )
    c2 = compression.prepare(
        batch,
        dict(
            projection,
            norm=_norm(batch, front, devices),
            main_cache=main.result,
            main_rotation=np.asarray(projection_k[2]).reshape(-1, 32, 2)[:4],
        ),
        device_ids=devices,
        placement=front["hc"]["cores"],
        targets=k.prefix,
        group_id=groups[0],
    )
    for i, v in enumerate(k.prefix):
        e = c2.fields[i, "latent"]
        if e.address.identity != v.address.identity or e.address.base != v.base or e.nbytes != v.nbytes:
            raise ValueError("C2 latent differs from K input prefix")
    tasks = dict(c2_compress=c2.arguments, k_project=(k.arguments, TaskArgs(), TaskArgs(), TaskArgs()))
    payload = np.ascontiguousarray(sparse["pool"]).tobytes()
    planned = ExitStack()
    try:
        mp = _declare(batch, planned, sources.main, tuple(_segments(main)), (main.pool[0],))
        ip = _declare(batch, planned, sources.index, tuple(_segments(index, k.targets)))
        for row in k.targets:
            for e in row:
                batch.runtime_write(batch.view(e.tensor(), child=e.child, core=e.core, address=e.address))
        result = CacheProducers(
            batch,
            sources,
            c2,
            k,
            main.result,
            index.result,
            c2.output("state", None),
            tasks,
            planned,
            (mp, ip),
            (main.pool[1], payload),
            indexer_qw.index_cache_basis(options),
        )
        result.validate()
        batch.callback(result.rollback)
        return result
    except BaseException as error:
        _abort(planned, error, batch.worker)
        raise


def publish_static(prepared):
    """Account for the completed SRAM prefix and the one owned copy to shared GM."""
    p = prepared
    if p.phase != "planned":
        raise ValueError("cache initialization has already retired")
    worker = p.batch.worker
    try:
        p.validate()
        for permit, issued in p.copies:
            storage.written(permit, issued)
        upload(worker, *p.pool, permit=p.copies[0][0])
        p.initial.close()
        main = storage.Image(worker, p.sources.main.regions)
        p.sources.reader.callback(main.close)
        index = storage.Image(worker, p.sources.index.regions)
        p.sources.stack.callback(index.close)
        p.main_cache["pool"]["generation"] = main
        for cache, fields, image in (
            (p.main_cache, ("pages",), main),
            (p.index_cache, (*c1_cache.INDEX_LAYOUTS, "split_pages", "combined_pages"), index),
        ):
            for name in fields:
                f = cache[name]
                f["image"] = replace(f["image"], batch=None, generation=image)
        p.images = (main, index)
        p.revisions = (0, 0)
        p.pool = p.copies = p.planned = ()
        p.phase = "ready"
        p.validate()
    except BaseException as error:
        p.phase = "aborted"
        _abort(p.initial, error, worker)
        raise


def begin_updates(prepared):
    """Acquire both ordered writer permits before making either cache visible to any future reader."""
    p = prepared
    if p.phase not in ("ready", "complete"):
        raise ValueError("cache cannot accept another update")
    p.validate()
    worker = p.batch.worker
    order = (
        p.compressor.pool_updates,
        tuple(storage.region("K row", e.address, e.nbytes) for row in p.key.targets for e in row),
    )
    pending = ExitStack()
    try:
        permits = (
            pending.enter_context(p.sources.main.writer(order[0])),
            pending.enter_context(p.sources.update_key(p.index_cache, p.key.start)),
        )
        plans = tuple(zip(p.images, p.revisions, permits, order, strict=True))
        for image, revision, permit, regions in plans:
            permit.expect(regions)
            storage.preflight(worker, regions, permit=permit, update=(image, revision), disjoint=True)
        for image, revision, permit, regions in plans:
            sent = storage.begin_writes(worker, regions, permit=permit, update=(image, revision))
            p.active += ((image, revision, permit, sent),)
        p.permits = pending
        p.phase = "updating"
        p.compressor.metadata.pop("completion", None)
        p.state = p.compressor.output("state", None)
    except BaseException as error:
        for image, revision, _, _ in p.active:
            try:
                image.complete(worker, revision=revision, error=error)
            except BaseException:
                storage.quarantine(worker)
                logging.getLogger(__name__).exception("Failed C2 update cleanup requires Worker teardown")
        _abort(pending, error, worker)
        p.active = ()
        p.phase = "aborted"
        raise


def submitted(prepared, run):
    p = prepared
    if p.phase != "updating" or not isinstance(run, RunHandle) or run is p.run or run.finalized:
        raise ValueError("K publication requires this invocation's actual submission")
    p.run = run
    for _, _, permit, sent in p.active:
        storage.written(permit, sent)
    p.phase = "submitted"


def finish_updates(prepared, run, error=None, *, confirmed=True):
    """Retire only the current root's writes. A timeout keeps the original permits and handle live."""
    p = prepared
    worker = p.batch.worker
    if not confirmed or isinstance(error, RunReclamationUnconfirmed):
        storage.quarantine(worker)
        p.phase = "quarantined"
        return None
    if error is None:
        if p.phase != "submitted" or run is not p.run or not run.finalized:
            raise ValueError("K publication requires this root's confirmed final wait")
    elif p.phase not in ("updating", "submitted") or (p.phase == "submitted" and run is not p.run):
        raise ValueError("cache update is not active for this invocation")
    failure = error
    for image, revision, _, _ in p.active:
        try:
            image.complete(worker, revision=revision, error=failure)
        except BaseException as exc:
            if failure is None:
                failure = exc
            else:
                logging.getLogger(__name__).exception("Secondary failure retiring C2 publication")
            if image.pending:
                storage.quarantine(worker)
    p.active = ()
    if failure is not None:
        p.phase = "aborted"
        _abort(p.permits, failure, worker)
        if error is None:
            raise failure
        return None
    try:
        p.permits.close()
        p.sources.main.require_published(worker)
        p.sources.index.require_published(worker)
        p.revisions = tuple(image.revision for image in p.images)
        p.phase = "complete"
        p.state = p.compressor.output("state", run)
        p.validate()
    except BaseException:
        p.phase = "aborted"
        raise
    p.compressor.metadata["completion"] = run
    return dict(main_cache=p.main_cache, index_cache=p.index_cache, c2_state=p.state)
