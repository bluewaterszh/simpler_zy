# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Keep the compressor's uploaded inputs and indirect MainCache write set together."""

import struct
from contextlib import ExitStack

from simpler.worker import RunReclamationUnconfirmed

from . import fixed_global_regions as storage
from .c1_cache import main_updates


def _operands(addresses, transport, peers, auxiliary):
    return tuple((a.identity, a.base) for a in addresses), tuple(transport), peers, tuple(auxiliary)


def _options(plan):
    return (
        tuple(plan.device_ids),
        tuple(plan.placement),
        tuple(tuple(ranks) for ranks in plan.ranks),
        plan.options["start"],
        plan.options["main"],
        plan.options["collect"],
        tuple(plan.options["owners"]),
        len(plan.options["batches"]),
        len(plan.metadata["batch_bindings"]),
        plan.pool_updates,
    )


def _device_writes(addresses, layout, options, ratio):
    for rank, address in enumerate(addresses):
        yield storage.region("C1 partial", address + layout.PARTIAL, 16384)
        if options["collect"]:
            yield storage.region("C1 gathered queries", address + layout.Q_GATHER, 17408)
            yield storage.region("C1 latent", address + layout.LATENT, 8192)
        if rank < 8 // ratio and options["main"]:
            yield storage.region("normalized", address + layout.NORMALIZED, 1024)
            yield storage.region("rotated", address + layout.ROTATED, 128)


class CompressorInputs:
    """Validate the same fixed image before submission and hold it until retirement."""

    def __init__(self, plan, cache, images, layout, ratio, *, permit=None):
        self.worker = plan.worker
        self.cache = cache
        self.options = _options(plan)
        self.permit = permit
        self.ratio = ratio
        self.uploads = plan.binding.uploads
        self.revision = 0
        self.transfers = tuple(plan.metadata["batch_transfers"])
        for transfer in self.transfers:
            if transfer is not None:
                self.uploads.borrow(r.endpoint for r in transfer.region_binding.regions)
        batches = plan.metadata.get("batch_storage", ((plan.addresses, plan.transport, plan.binding, plan.auxiliary),))
        self.operands = tuple(_operands(*batch) for batch in batches)
        self.writes = tuple(tuple(_device_writes(b[0], layout, plan.options, ratio)) for b in batches)
        if cache is not None:
            self.image = cache["pool"]["generation"]
            self.revision = self.image.revision
            self._verify_descriptors(plan, images, layout)
            storage.preflight(self.worker, plan.pool_updates, permit=permit, update=(self.image, self.revision))
            if permit is not None:
                permit.expect(plan.pool_updates)
        # Include all later batch tables and resident transfers before any copy.
        with ExitStack() as protected:
            if cache is not None:
                self.image.retain(self.worker, protected)
            storage.preflight(
                self.worker,
                (storage.region("compressor arena", a, layout.ARENA) for b in batches for a in b[0]),
                disjoint=True,
            )
            self.uploads.initialize()

    def _verify_descriptors(self, plan, images, layout):
        # These are the exact immutable PAGES and MAIN bytes passed to upload.
        start = plan.options["start"] // self.ratio
        readers = 8 // self.ratio
        pool = self.cache["pool"]
        pages = self.cache["table"].tobytes()
        for i, update in enumerate(plan.pool_updates):
            rank = i % readers
            image = images[rank]
            pointer, rows = struct.unpack("<QQ", image[layout.MAIN])
            child = plan.options["owners"][rank] % 4
            owner = next(o for o in pool["owners"] if o % 4 == child)
            if pointer != pool["addresses"][owner].base:
                raise ValueError("compressor embedded MAIN differs from its selected home")
            table = image[layout.PAGES]
            if rows != pool["shape"][0] or pages != table:
                raise ValueError("compressor embedded PAGES or MAIN shape changed")
            page = struct.unpack_from("<I", table, 4 * ((start + i) // 128))[0]
            slot = page * 128 + (start + i) % 128
            if slot >= rows or pointer + slot * 320 not in update.starts or update.size != 320:
                raise ValueError("compressor embedded MAIN destination differs from the approved row")

    def validate(self, plan, batch):
        self.uploads.verify()
        current = _operands(plan.addresses, plan.transport, plan.binding, plan.auxiliary)
        batches = plan.metadata.get("batch_storage", ((plan.addresses, plan.transport, plan.binding, plan.auxiliary),))
        if (
            self.worker is not plan.worker
            or self.options != _options(plan)
            or tuple(_operands(*entry) for entry in batches) != self.operands
            or tuple(plan.metadata["batch_transfers"]) != self.transfers
            or current != self.operands[batch if plan.options["collect"] else 0]
            or any(t is not b["transfer"] for t, b in zip(self.transfers, plan.metadata["batch_bindings"], strict=True))
        ):
            raise ValueError("compressor changed its prepared operands")
        for transfer in self.transfers:
            if transfer is not None:
                transfer.validate()
        if self.cache is not None:
            self.image.require(self.worker, self.revision)
            rows = (8 // self.ratio) * len(self.transfers)
            expected = main_updates(self.worker, self.cache, plan.device_ids, plan.options["start"] // self.ratio, rows)
            if expected != plan.pool_updates or self.cache["pool"]["generation"] is not self.image:
                raise ValueError("compressor pool publication changed after preparation")
            storage.preflight(self.worker, expected, permit=self.permit, update=(self.image, self.revision))
            if self.permit is not None:
                self.permit.expect(expected)
        storage.preflight(self.worker, self.writes[batch if plan.options["collect"] else 0])

    def submit(self, plan, batch, graph, calls, *, local=None):
        self.validate(plan, batch)
        image = self.image if self.cache is not None else None
        revision, permit = self.revision, self.permit
        with ExitStack() as pending:
            self.uploads.image.retain(self.worker, pending)
            if local is not None:
                local.retain(self.worker, pending)
            storage.begin_writes(self.worker, self.writes[batch if plan.options["collect"] else 0])
            issued = ()
            if image is not None:
                issued = storage.begin_writes(self.worker, plan.pool_updates, permit=permit, update=(image, revision))
            held = pending.pop_all()

        def launch(orch, args, config):
            graph(orch, args, config)
            storage.written(permit, issued)

        retired = False

        def completed(error):
            nonlocal retired
            if retired:
                raise ValueError("compressor completion already retired")
            retired = True
            if isinstance(error, RunReclamationUnconfirmed):
                storage.quarantine(self.worker)
                return
            try:
                if image is not None:
                    image.complete(self.worker, revision=revision, error=error)
                    self.revision = image.revision
            finally:
                held.close()

        if calls is not None:
            return calls.submit(launch, callback=completed)
        try:
            return self.worker.submit(launch, completion_callback=completed)
        except BaseException:
            if not retired:
                storage.quarantine(self.worker)
            raise
