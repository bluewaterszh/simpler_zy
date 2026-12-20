# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Reconstruct conditional byte costs from actual endpoints and submitted Block rows."""

import json
from pathlib import Path

from ...common.deployment import FA_GROUPS


def validate(plan, *, requested=None, exclusion=None):
    """Find a dual certificate on all physical slots, including unused alternatives."""
    slots, rows = plan["slots"], plan["rows"]
    chosen = {r["chosen"] for r in rows}
    assert len(set(slots)) == len(slots)
    assert len(chosen) == len(rows) == len({r["shard"] for r in rows})
    assert chosen == set(plan["selected"]) <= set(slots)
    if requested is not None:
        assert len(requested) == len(rows) and tuple(requested) == tuple(r["chosen"] for r in rows), (
            "requested placement"
        )
        assert exclusion in (
            "explicit scan_placement row in this invocation",
            "explicit attention placement row in this invocation",
        )
    moves = []
    for row in rows:
        cost, current = row["cost"], row["chosen"]
        assert set(cost) == set(slots) and type(cost[current]) is int
        for other, size in cost.items():
            if requested is not None and other != current:
                assert size == exclusion, "missing or wrong requested exclusion"
                continue
            assert not isinstance(size, str), "exclusion without a corresponding placement request"
            assert type(size) is int and size >= 0
            moves.append((current, other, size - cost[current]))
    price = dict.fromkeys(slots, 0)
    for _ in slots:
        changed = False
        for src, dst, difference in moves:
            alternative = price[src] + difference
            if price[dst] > alternative:
                price[dst] = alternative
                changed = True
        if not changed:
            break
    else:
        raise AssertionError("a physical slot exchange lowers the selected cost")
    assert all(price[k] == 0 for k in set(slots) - chosen), "cheaper unused physical slot"
    achieved, bound = 0, sum(price.values())
    for row in rows:
        cost, site = row["cost"], row["chosen"]
        value = cost[site] - price[site]
        assert all(value + price[k] <= c for k, c in cost.items() if type(c) is int)
        bound += value
        achieved += cost[site]
    assert achieved == bound
    return dict(
        chosen_bytes=achieved, full_min=bound, selected_min=bound, excess_bytes=0, columns=len(slots), rows=len(rows)
    )


def _site(e):
    return f"D{e.device_id}/C{e.core}"


def _one(name, chosen, costs):
    assert costs[chosen] == min(costs.values()), name
    return dict(shard=name, chosen=chosen, cost=costs)


def _coupled(token, universe, scan, scoring, lanes, roots, primary, endpoints):
    """Check changing the merge, one primary or one reduction root with the other placements fixed."""
    widths = [min(128, max(0, scan["count"] - 128 * i)) for i in range(4)]
    merge, terminal = roots

    def changes(site):
        summary = sum(6 * n for place, (_, _, _, n) in zip(scoring, scan["parts"], strict=True) if place != site)
        returned = 4 * (scan["count"] + 1) * (site != terminal)
        ids = sum(4 * n for i, n in enumerate(widths, 1) if {lanes[i], lanes[i + 5]}.isdisjoint({site, terminal}))
        return summary + returned + ids

    rows = [_one(f"t{token}.merge", merge, {x: changes(x) for x in universe})]
    for i, src in primary.items():
        n = widths[i - 1]
        costs = {x: 320 * n * (1 + (x != lanes[i]) + (x != lanes[i + 5])) + 4 * n * (x not in roots) for x in universe}
        rows.append(_one(f"t{token}.lane{i}", src, costs))
    for half, endpoint in enumerate(endpoints):
        owners = lanes[5 * half : 5 * half + 5]
        dest = _site(endpoint)
        costs = {x: (5 - (x in owners)) * (65536 + 128) + 32768 * (x != dest) for x in universe}
        rows.append(_one(f"t{token}.half{half}", dest, costs))
    return rows


class Domain:
    def __init__(self, binding, inputs, requested):
        self.binding = binding
        self.visible = inputs["attention"]["visible"]
        self.requested = requested
        self.slots = [f"D{d}/C{c}" for d in binding.device_ids for c in range(30)]
        assert len(set(self.slots)) == 120
        self.scan = []
        self.partial = []
        self.coupled = []

    def add(self, t, scan, scan_row, fa_row, primary):
        binding = self.binding
        device = binding.device_ids[t // 2]
        physical = [f"D{device}/C{c}" for c in scan_row]
        heads = [f"D{device}/C{c}" for c in fa_row]
        readers = {i: f"D{device}/C{c}" for i, c in primary.items()}
        roots = _site(scan["merge"]), _site(scan["root"])
        index = binding.outputs["index_cache"]
        local = {_site(e) for e in index["split_k"]["endpoints"].values()}
        assert len(local) == 8 and local == {_site(e) for e in index["split_s"]["endpoints"].values()}
        records = binding.scan_producer.index.scan_inputs
        keys = {(t, s) for s, row in enumerate(scan["parts"]) if row[2]}
        operands = {physical[s] for _, s in keys}
        for name in ("scan_q", "scan_weights"):
            assert {key for key in records[name] if key[0] == t} == keys
            assert all(_site(records[name][t, s]) == physical[s] for _, s in keys)
        fixed = self.requested is not None and self.requested["scan"] is not None
        for s, chosen in enumerate(physical):
            _, _, n, k = scan["parts"][s]
            costs = {}
            for site in self.slots:
                if fixed and site != chosen:
                    costs[site] = "explicit scan_placement row in this invocation"
                else:
                    costs[site] = (
                        68 * n * (site not in local)
                        + 6 * k * (site != roots[0])
                        + 2240 * (n > 0 and site not in operands)
                    )
            self.scan.append(dict(shard=f"t{t}.s{s}", chosen=chosen, cost=costs))
        self._heads(t, scan, heads, readers, roots)
        ends = binding.stages["attention"].output_endpoints[2 * t : 2 * t + 2]
        self.coupled.extend(_coupled(t, self.slots, scan, physical, heads, roots, readers, ends))

    def _heads(self, t, scan, heads, readers, roots):
        front = self.binding.stages["front"].outputs
        windows = {_site(e) for e in front["window"].values()}
        rows = len({int(x) for x in self.visible[t] if x >= 0})
        fixed = self.requested is not None and self.requested["attention"] is not None
        for block, chosen in enumerate(heads):
            h, lane = divmod(block, 5)
            queries = {_site(front["query"][rank]) for rank in FA_GROUPS[2 * t + h]}
            count = min(128, max(0, scan["count"] - 128 * (lane - 1))) if lane else 0
            costs = {}
            for site in self.slots:
                if fixed and site != chosen:
                    costs[site] = "explicit attention placement row in this invocation"
                else:
                    query = 32768 * (site not in queries)
                    window = 544 * rows * (not lane and site not in windows)
                    ids = 4 * count * (readers.get(lane) == chosen and site not in roots)
                    costs[site] = query + window + ids
            self.partial.append(dict(shard=f"t{t}.h{h}.l{lane}", chosen=chosen, cost=costs))

    def finish(self):
        assert len(self.scan) == 120 and len(self.partial) == 80
        target = Path(self.binding.capture_prefix + "-layer")
        summary = {}
        for name, rows in (("score", self.scan), ("partial", self.partial)):
            plan = dict(rows=rows, slots=self.slots, selected=[r["chosen"] for r in rows])
            if self.binding.capture_prefix:
                (target / f"{name}.json").write_text(json.dumps(plan, indent=2) + "\n")
            placement = "scan" if name == "score" else "attention"
            requested = None if self.requested is None else self.requested[placement]
            fixed = None
            if requested is not None:
                width = 30 if name == "score" else 20
                assert len(requested) == 4 and all(len(set(row)) == len(row) == width for row in requested)
                fixed = tuple(
                    f"D{device}/C{core}"
                    for device, row in zip(self.binding.device_ids, requested, strict=True)
                    for core in row
                )
            reason = (
                "explicit scan_placement row in this invocation"
                if name == "score"
                else "explicit attention placement row in this invocation"
            )
            summary[name] = validate(plan, requested=fixed, exclusion=reason)
        if self.binding.capture_prefix:
            (target / "coupled.json").write_text(json.dumps(self.coupled, indent=2) + "\n")
        return summary
