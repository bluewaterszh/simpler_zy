# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind the Indexer to the pending front and the exact ordered Scan roles."""

from contextlib import ExitStack
from dataclasses import dataclass, field

from simpler.task_interface import DataType

from .....common import fixed_global_regions as storage
from .....common import indexer_qw
from .....common.deployment import LI_GROUPS, core_lists, require_die
from .....operators.hc_qa.kernels.orchestration.layout import FIELDS
from .....operators.q.kernels.orchestration import deploy as query
from .....operators.weights.kernels.orchestration import deploy as weights
from ....l0_swa.kernels.orchestration.deploy import index_projection


def _active(scan_plan, options, q_placement):
    pinned = core_lists(q_placement, 30) if q_placement is not None else None
    seen = set()
    active = {}
    start = options["index_start"]
    if (
        options["index_ratio"] != 2
        or type(start) is not int
        or not 0 <= start <= 131072 - 8
        or len(scan_plan.sites) != 8
        or len(scan_plan.rows) != 8
    ):
        raise ValueError("Indexer requires the C2 Scan plan for this eight-token batch")
    for t, group in enumerate(LI_GROUPS):
        visible = (start + t + 1) // 2
        blocks = (visible + 7) // 8
        for s, (owner, site, n) in enumerate(zip(group, scan_plan.sites[t], scan_plan.rows[t], strict=True)):
            child, core = site
            first = blocks * s // 15
            end = blocks * (s + 1) // 15
            if (
                type(child) is not int
                or type(core) is not int
                or type(n) is not int
                or child != t // 2
                or not 0 <= core < 30
                or (child, core) in seen
                or n != min(visible, 8 * end) - 8 * first
            ):
                raise ValueError("Indexer and Scan differ on the active fragment or physical owner")
            if pinned is not None and pinned[child][owner % 30] != core:
                raise ValueError("explicit Scan placement differs from the actual Q and W owners")
            seen.add((child, core))
            if n:
                active[t, s] = (child, core)
    return active


def _front(batch, front, devices):
    hc = front["hc"]
    qkv = front["qkv"]
    if front["batch"] is not batch or front["worker"] is not batch.worker or tuple(front["device_ids"]) != devices:
        raise ValueError("Indexer requires the front in the same batch and Device order")
    qa = core_lists(hc["cores"], 20)
    query_rows = core_lists(qkv["query_cores"], 16)
    if any(not set(q) <= set(dense) for q, dense in zip(query_rows, qa, strict=True)):
        raise ValueError("Indexer QR replicas are outside the HC/QA cohort")
    norm = []
    for r in range(80):
        c = r % 4
        k = qa[c][r // 4]
        address = hc["allocations"][c][k] + FIELDS["norm"][0]
        original = front["outputs"]["norm"]["windows"][c][k]
        if tuple(original.shapes) != (8, 64) or DataType(original.dtype) != DataType.BFLOAT16:
            raise ValueError("Indexer requires the actual BF16 norm projection")
        operand = batch.view(original, child=c, core=k, address=address)
        if operand.device != devices[c]:
            raise ValueError("HC norm does not belong to the selected Device")
        norm.append(operand)
    targets, tables = front["delivery"]["qr"]
    if len(targets) != 64 or len(tables) != 64:
        raise ValueError("incomplete QR replica or peer table")
    qr = []
    for r in range(64):
        c = r % 4
        k = query_rows[c][r // 4]
        base = qkv["allocations"][c][k]
        target = targets[r]
        if (
            target.buffer != base.tensor((10560,), DataType.UINT8).buffer
            or tuple(target.shapes) != (10560,)
            or DataType(target.dtype) != DataType.UINT8
            or target.byte_offset != base.tensor((10560,), DataType.UINT8).byte_offset
            or tuple(target.strides) != (1,)
            or tuple(tables[r].shapes) != (3200,)
            or DataType(tables[r].dtype) != DataType.UINT8
        ):
            raise ValueError(f"wrong K226 QR delivery at rank {r}")
        pair = []
        for name, offset, width in (("qr_input", 0, 1280), ("qr_scales", 10240, 40)):
            view = front["outputs"][name]["operands"][c][k]
            tensor = view.tensor
            if (
                view.child != c
                or view.core != k
                or view.device != devices[c]
                or view.address is None
                or view.address.identity != base.identity
                or view.base != base.base + offset
                or not view.contiguous
                or view.nbytes != 8 * width
                or tuple(tensor.shapes) != (8, width)
                or DataType(tensor.dtype) != DataType.UINT8
            ):
                raise ValueError(f"incorrect {name} replica for logical rank {r}")
            batch.retain(view)
            pair.append(view)
        qr.append(tuple(pair))
    return tuple(norm), tuple(qr)


@dataclass
class Prepared:
    batch: object
    front: object
    scan_plan: object
    arguments: dict
    projection: object
    delivery: object
    scan_inputs: dict
    scan_operands: dict
    allocations: tuple
    cleanup: ExitStack
    signature: tuple = field(init=False, repr=False)

    def _signature(self):
        qr = self.projection
        front = self.front
        return (
            self.batch,
            front["batch"],
            front["worker"],
            tuple(front["device_ids"]),
            tuple((tuple(t), tuple(n)) for t, n in zip(self.scan_plan.sites, self.scan_plan.rows, strict=True)),
            tuple((name, tuple(map(storage.arguments, tasks))) for name, tasks in self.arguments.items()),
            self.projection,
            self.delivery,
            self.allocations,
            tuple((key, tuple(value.items())) for key, value in self.scan_operands.items()),
            tuple((key, tuple(self.scan_inputs[key].items())) for key in self.scan_operands),
            self.scan_inputs["query_rows"],
            tuple(qr.tables.items()),
            tuple(
                (
                    site,
                    f.arena,
                    f.rank,
                    f.query,
                    tuple(f.offsets.items()),
                    tuple(f.sizes.items()),
                    tuple(f.outputs.items()),
                )
                for site, f in qr.frames.items()
            ),
            tuple(tuple(tensors) for tensors in front["delivery"]["qr"]),
            tuple(
                (c, k, front["outputs"]["norm"]["windows"][c][k])
                for c, row in enumerate(front["hc"]["cores"])
                for k in row
            ),
            tuple(
                (name, c, k, front["outputs"][name]["operands"][c][k])
                for name in ("qr_input", "qr_scales")
                for c, row in enumerate(front["qkv"]["query_cores"])
                for k in row
            ),
            tuple((c, k, front["hc"]["allocations"][c][k]) for c, row in enumerate(front["hc"]["cores"]) for k in row),
        )

    def __post_init__(self):
        self.signature = self._signature()

    def validate(self):
        if self.signature != self._signature():
            raise ValueError("Indexer Q/W operands, allocation or active Scan roles changed")
        self.delivery.validate()


def prepare(batch, inputs, front, *, scan_plan, device_ids, q_placement=None, group_ids=(3, 4)):
    devices = tuple(device_ids)
    require_die(batch.worker, devices)
    if tuple(group_ids) != (3, 4):
        raise ValueError("Indexer requires the HC and full-die Group leases")
    options = inputs["options"]
    active = _active(scan_plan, options, q_placement)
    norm, qr = _front(batch, front, devices)
    params = index_projection(inputs)
    encoded = indexer_qw.projection_fields(dict(params, options=options))
    owner = next((r for r, e in enumerate(norm) if (e.child, e.core) in active.values()), 0)
    w = weights.prepare(
        batch.worker,
        dict(
            mode="projection_pipeline",
            fixtures=indexer_qw.weight_shards(params["ww"]),
            weight_owner=owner,
            kernel_id=indexer_qw.QW_IDS["weights"],
        ),
        device_ids=devices,
        batch=batch,
        norm_operands=norm,
        group_id=group_ids[0],
    )
    q = query.prepare_rows(
        batch, dict(encoded, kernel_id=indexer_qw.QW_IDS["q"]), device_ids=devices, qr=qr, active=active, weights=w
    )
    cleanup = ExitStack()
    batch.callback(cleanup.close)
    for child in (w, q):
        cleanup.callback(child.cleanup.pop_all().close)
    arguments = dict(idx_weights=w.arguments, idx_qb=q.arguments[0], idx_post=q.arguments[1])
    allocations = tuple(ep.tensor() for child in (w, q) for ep in child.allocations)
    return Prepared(
        batch, front, scan_plan, arguments, q, w, dict(q.endpoints, query_rows=1), q.operands, allocations, cleanup
    )
