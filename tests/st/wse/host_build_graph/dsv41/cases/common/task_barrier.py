# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check actual DSv4.1 producer and consumer boundaries in native WSE recordings."""

import json
import os
from collections import defaultdict
from pathlib import Path

from simpler_setup.tools.wse.barrier_records import associate, endpoint, read_records
from simpler_setup.tools.wse.memory_capture import dispatch_files

from .graph_dependencies import assert_front_branch_independence, assert_layer_graph


def _groups(path, *, entry=None):
    folders = [
        file.parent
        for file in dispatch_files(path, "dispatch_identity.json")
        if entry is None or json.loads(file.read_bytes())["callable_digest"] == entry.digest.hex()
    ]
    assert folders, f"no matching dispatches at {path}"
    rows, headers, issues = read_records(
        path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID")
    )
    kernels, _ = associate(rows, issues)
    assert not issues and kernels, (path, issues)
    assert len({header["owner_instance_id"] for header in headers.values()}) == 1
    groups = defaultdict(list)
    for begin, end in kernels.values():
        groups[begin["run_id"], begin["task_slot"]].append((begin, end))
    return groups


def _members(devices, cores):
    return {(device, core, pe) for device in devices for core in cores for pe in range(4)}


def _covers(group, expected):
    return {endpoint(begin) for begin, _ in group} == expected and {
        (begin["group_size"], begin["group_index"]) for begin, _ in group
    } == {(4, child) for child in range(4)}


def _bounds(records):
    return min(start["monotonic_ns"] for start, _ in records), max(end["monotonic_ns"] for _, end in records)


def _ordered(stages):
    previous = None
    for name, (begin, end) in stages:
        if previous is not None:
            assert previous[1] <= begin, f"{name} began before all {previous[0]} PEs returned"
        previous = name, end


def _stage(path, expected, *, terminal=False):
    groups = _groups(path)
    candidates = [groups[max(groups)]] if terminal else groups.values()
    assert any(_covers(group, expected) for group in candidates), f"incomplete producer or consumer at {path}"
    return path.name, _bounds([pair for group in groups.values() for pair in group])


def check_compressor(path, entry, devices, placement, *, batches, collect):
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        return
    expected = {(devices[child], core, pe) for child, core in placement for pe in range(4)}
    groups = _groups(path, entry=entry)
    runs = defaultdict(list)
    # The L3 ring allocates monotonic slots within each run. Execution order
    # comes from the paired kernel events, independent of slot allocation.
    for (run, slot), group in sorted(groups.items()):
        assert _covers(group, expected) and len(group) == len(expected), (run, slot)
        runs[run].append(((run, slot), _bounds(group)))
    assert len(runs) == batches
    for phases in runs.values():
        assert len(phases) == (4 if collect else 3)
    _ordered([stage for phases in runs.values() for stage in phases])


def _sequence(path, devices, phases):
    """Match ordered full cohorts while allowing parallel publication batches between them."""
    groups = _groups(path)
    remaining = iter(sorted(groups.items()))
    matched = []
    for name, expected in phases:
        for _, group in remaining:
            cohort = (
                _covers(group, expected)
                if len({d for d, _, _ in expected}) == 4
                else {endpoint(begin) for begin, _ in group} == expected
                and all(begin["group_size"] == 1 for begin, _ in group)
            )
            if cohort and len(group) == len(expected):
                matched.append((name, _bounds(group)))
                break
        else:
            raise AssertionError(f"{path} missing {name} on {devices}")
    _ordered(matched)
    return path.name, _bounds([pair for group in groups.values() for pair in group])


def check_projection(
    path, devices, *, resident=False, with_k=False, li=False, scan=False, retrieve=False, binding=None
):
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        return None
    full = _members(devices, range(20 if li else 30))
    dense = _members(devices, range(20))
    phases = []
    if li and resident:
        phases.extend((("QA", dense), ("bound input fixture", dense)))
    q_members = full
    w_members = dense
    if binding is not None:
        q_members = {(devices[c], k, pe) for c, k, _ in binding.q_binding.placement for pe in range(4)}
        w_members = {(devices[c], k, pe) for c, k in binding.weight_binding.placement for pe in range(4)}
        assert len(q_members) == len(full) and len(w_members) == 320
    phases.extend((name, q_members) for name in ("QR delivery", "Q projection", "RoPE gather", "Q encoding"))
    if resident and binding is not None and binding.weight_binding.transfers is not None:
        phases.append(("normalized-X delivery", full))
    phases.append(("weights projection, reduction and postprocess", w_members))
    if with_k:
        assert binding is not None
        if binding.k_binding.delivery is not None:
            phases.append(("latent delivery", full))
        phases.append(("K pipeline", _members(devices[:1], binding.k_binding.cores)))
    if scan:
        phases.append(("scan weights", full))
    if retrieve:
        phases.append(("scan", full))
    return _sequence(path, devices, phases)


def _key(path, devices, compressed):
    phases = [("latent delivery", _members(devices, range(30)))] if compressed else []
    phases.append(("K pipeline", _members(devices[:1], range(8))))
    return _sequence(path, devices, phases)


def check_cache_writeback(path, devices, batches, *, compressed, scan=False):
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        return
    stages = []
    if compressed:
        stages.append(_stage(path / "compressor", _members(devices, range(20))))
    for batch in range(batches):
        root = path / f"batch_{batch}"
        stages.append(_key(root / "prepare", devices, compressed))
        stages.append(_stage(root / "read_latest", _members(devices, range(30))))
    if scan:
        stages.append(check_projection(path / "scan", devices, scan=True, retrieve=True))
    _ordered(stages)


def _layer_orders(binding, child):
    stages = binding.stages
    front = stages["front"]
    dense = tuple(front["hc"]["cores"][child])
    kv = tuple(front["qkv"]["kv_cores"][child])
    query = tuple(front["qkv"]["query_cores"][child])
    full = tuple(range(30))
    post = binding.scan_producer.index.scan_inputs["scan_q"]
    orders = {
        201: dense,
        229: dense + kv,
        18: kv,
        20: kv[:8],
        61: dense,
        131: dense,
        1: dense,
        14: dense,
        226: front["qr_cores"][child],
        17: query,
        "qb": query,
        216: full,
        221: full,
        "post": [post[key].core for key in sorted(post) if post[key].child == child],
        138: binding.scan_audit["scan_rows"][child],
        134: binding.scan_audit["attention_rows"][child],
        26: stages["wo_input"]["cores"][child][:16],
        101: stages["wo_projection"]["cores"][child],
        234: stages["hc_ffn"]["cores"][child],
    }
    for k, name in ((238, "gate"), (244, "ffn")):
        orders[k] = [r % 30 for r in stages[name]["owners"] if r // 30 == child]
    if child == 0:
        orders[132] = stages["key"].cores
    return orders


def _layer_groups(binding, orders):
    devices = binding.device_ids
    expected = {}
    for child, device in enumerate(devices):
        if child == 0:
            expected[132, device, 0] = (_members((device,), orders[device][132]), 5)
        expected[26, device, 0] = (_members((device,), orders[device][26]), 3)
        for index in range(2):
            token = 2 * child + index
            blocks = orders[device][138][15 * index : 15 * index + 15]
            n = binding.scan_audit["scan_rounds"][token]
            if n:
                expected[138, device, index] = (_members((device,), blocks), n)
            paired = binding.scan_audit["paired_cores"][token]
            if paired:
                expected[134, device, index] = (_members((device,), paired), 2)
    extra = 2 * bool(binding.stages["front"]["hc"]["mask"])
    exchange = 2 * bool(binding.stages["wo_projection"]["exchange"])
    keep = int(binding.stages["ffn"]["keep_down_shards"])
    for kernel, group, count in (
        (201, 3, 3 + extra),
        (229, 4, 2),
        (18, 7, 3),
        (61, 3, 4),
        (131, 3, 3),
        (1, 3, 3),
        (226, 3, 2),
        (216, 4, 2),
        (221, 4, 2),
        (138, 4, 2),
        (134, 2, 20),
        (101, 6, 2 + exchange),
        (234, 5, 9),
        (238, 5, 7),
        (238, 4, 5),
        (244, 4, 5 + keep),
    ):
        members = {(d, k, pe) for d in devices for k in orders[d][kernel] for pe in range(4)}
        if kernel == 238 and group == 5:
            gate = binding.stages["gate"]
            selected = [gate["owners"][rank] for rank in gate["scores"]]
            members = {(devices[x // 30], x % 30, pe) for x in selected for pe in range(4)}
            assert members == expected[234, None, 5][0]
        expected[kernel, None, group] = members, count
    return expected


def _layer(binding, path):
    folders = [p.parent for p in dispatch_files(path, "dispatch_identity.json")]
    devices = binding.device_ids
    assert len(folders) == 4
    rows, headers, issues = read_records(
        path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID")
    )
    kernels, rounds = associate(rows, issues)
    assert not issues and len(headers) == 4, issues
    assert len({(h["owner_instance_id"], h["run_id"], h["task_slot"]) for h in headers.values()}) == 1
    tasks, lookup, orders = {}, {}, {}
    for folder in folders:
        device = json.loads((folder / "wse_sram.json").read_bytes())["device_id"]
        assert device in devices and device not in tasks
        child = devices.index(device)
        orders[device] = _layer_orders(binding, child)
        assert_front_branch_independence(folder / "deps.json")
        tasks[device] = assert_layer_graph(
            json.loads((folder / "deps.json").read_bytes()), child, len(orders[device]["post"])
        )
        assert orders[device].keys() == tasks[device].keys()
        lookup.update({(device, task): role for role, task in tasks[device].items()})
    actual = defaultdict(list)
    for begin, end in kernels.values():
        d = begin["device_id"]
        assert begin["group_size"] == 4 and begin["group_index"] == devices.index(d)
        actual[d, str(begin["task_id"])].append((begin, end))
    assert len(actual) == 85 and set(actual) == set(lookup)
    for (d, task), events in actual.items():
        role = lookup[d, task]
        order = orders[d][role]
        assert len(events) == 4 * len(order)
        assert {(r["block_idx"], endpoint(r)) for r, _ in events} == {
            (i, (d, core, pe)) for i, core in enumerate(order) for pe in range(4)
        }, (d, role)
    for d in devices:
        _ordered([(kernel, _bounds(actual[d, tasks[d][kernel]])) for kernel in (138, 134, 26)])
    expected = _layer_groups(binding, orders)
    observed = defaultdict(set)
    evidence = []
    for barrier in rounds:
        sample = barrier["arrivals"][0]
        assert barrier["complete"]
        if sample["kind"] != "group":
            continue
        group = sample["group_id"]
        d = sample["device_id"]
        kernel = lookup[d, str(sample["task_id"])]
        key = kernel, d if group < 2 else None, group
        assert key in expected and sample["epoch"] not in observed[key], key
        assert {endpoint(event) for event in barrier["arrivals"].values()} == expected[key][0], key
        for rank, event in barrier["arrivals"].items():
            assert str(event["task_id"]) == tasks[event["device_id"]][kernel]
            release = barrier["releases"][rank]
            assert endpoint(event) == endpoint(release) and event["task_id"] == release["task_id"]
        evidence.append(
            dict(
                kernel=kernel,
                group=group,
                device=key[1],
                generation=sample["group_generation"],
                epoch=sample["epoch"],
                arrivals=len(barrier["arrivals"]),
                releases=len(barrier["releases"]),
            )
        )
        observed[key].add(sample["epoch"])
    assert observed.keys() == expected.keys(), set(observed) ^ set(expected)
    for key, epochs in observed.items():
        assert len(epochs) == expected[key][1] and max(epochs) - min(epochs) + 1 == len(epochs), (key, epochs)
    report = dict(tasks=tasks, groups=evidence, dispatches=list(headers.values()))
    (path / "checked_groups.json").write_text(json.dumps(report, indent=2) + "\n")
    return path.name, _bounds(kernels.values())


def check_layer(binding, layer, *, combine=False, replay=None):
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1" or not binding.capture_prefix:
        return
    devices = binding.device_ids
    full = _members(devices, range(30))
    dense = _members(devices, range(20))
    attention = _members(devices, [core for core in range(30) if core % 3 != 2])

    def stage(name, members):
        return _stage(Path(f"{binding.capture_prefix}-{name}"), members, terminal=name in ("output_ffn", "combine"))

    if layer in (2, 14):
        spans = [_layer(binding, Path(binding.capture_prefix + "-layer"))]
        if replay is not None:
            spans.append(_layer(binding, replay))
        if combine:
            spans.append(stage("combine", dense))
        _ordered(spans)
        return
    if layer in (20, 24):
        projection = check_projection(
            Path(binding.capture_prefix + "-index_project"),
            devices,
            resident=True,
            with_k=layer == 20,
            binding=binding.stages["index_project"],
        )
        delivery = stage("scan_inputs", full)
    fetch_attention = (("fetch", attention), ("attention", attention))
    if layer == 20:
        _ordered(
            [
                stage("compressor", dense),
                projection,
                delivery,
                stage("retrieve", full),
                stage("gen_cand_pool", full),
                _sequence(Path(binding.capture_prefix + "-indexed_attention"), devices, fetch_attention),
            ]
        )
    if layer == 24:
        scan = _sequence(Path(binding.capture_prefix + "-reindex"), devices, (("scan", full), *fetch_attention))
        _ordered([projection, delivery, scan])
    if layer == 25:
        _sequence(Path(binding.capture_prefix + "-c1_reuse_fa"), devices, fetch_attention)
    if combine:
        _ordered([stage("output_ffn", full), stage("combine", dense)])
        for name in ("x", "pre_mix"):
            assert [(ep.child, ep.core) for ep in binding.outputs[name]] == [(r % 4, r // 4) for r in range(80)]
