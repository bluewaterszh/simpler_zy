# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""The Scan wire record and its per-role SRAM intervals."""

from dataclasses import dataclass, field

from .....common.index_scan_inputs import SELECTION

STRIPES = 15
BLOCKS = 30
FIELDS = 5
HEADER = 128
ABSENT = 0xFFFFFFFF
ACTIVE = 1
MERGE = 2
ROOT = 4
C1 = 8
RESCAN = 16
GATHER = 32
RETURN = 64
LOCAL_CACHE = 128
PREPADDED = 256
OBSERVE = 512
CANDIDATES = 1024
SCRATCH_BYTES = {128: 31232, 1024: 40448, 8192: 112128, 16384: 194048}


def align(n, boundary=512):
    return (n + boundary - 1) // boundary * boundary


def sentinel_offset(capacity):
    return align(2 * (capacity + 32)) + 2 * align(4 * (capacity + 32))


def counter_offset(capacity):
    # The final int32_t in Scratch follows the three arrays of 2048 + 32 selected elements.
    selection_bytes = 4 * (2048 + 32)
    return sentinel_offset(capacity) + 2 * align(selection_bytes) + selection_bytes


def _rescan_limits(visible, stripe):
    # Candidate order and count are runtime data. Each additional 15 blocks
    # increases every stripe's share by exactly one.
    limit = min((visible + 7) // 8, 2048)
    blocks = max(
        n * (stripe + 1) // STRIPES - n * stripe // STRIPES for n in range(max(0, limit - STRIPES + 1), limit + 1)
    )
    return min(visible, 8 * blocks), min(visible, 8 * limit, STRIPES * (SELECTION - 1))


def scratch_writes(frame):
    """Union of field prefixes used by successive selections in this arena."""
    rows, total = frame.fragment.rows, frame.total
    if frame.flags & RESCAN:
        rows, total = _rescan_limits(frame.visible, frame.stripe)
    blocks = frame.block_capacity
    merged = total if frame.flags & MERGE else 0
    merged_blocks = (frame.visible + 7) // 8 if frame.flags & MERGE and frame.flags & CANDIDATES else 0
    count = max(rows, blocks, merged, merged_blocks)
    if not count:
        return
    if count > frame.capacity:
        raise ValueError("Scan selection exceeds its scratch capacity")

    local = max(min(rows, SELECTION - 1), blocks)
    selected = min(merged, SELECTION - 1)
    if frame.flags & (C1 | CANDIDATES):
        selected = align(selected, 32)
    selected = max(local, selected, align(min(merged_blocks, 2048), 32))
    ids = sentinel_offset(frame.capacity)
    slots = counter_offset(frame.capacity)
    hist = align(slots + 4)
    # C++ Scratch keeps the same alignment and capacity even for a short tile.
    yield 0, 2 * count
    yield align(2 * (frame.capacity + 32)), 4 * count
    yield ids - align(4 * (frame.capacity + 32)), 4 * max(rows, blocks)
    yield ids, 4 * selected
    yield ids + align(4 * (2048 + 32)), 4 * local
    yield slots, 4
    yield hist, 512 * 4
    yield hist + 512 * 4, 4


@dataclass(frozen=True)
class Stripe:
    first: int
    end: int
    rows: int

    @property
    def take(self):
        return min(self.rows, SELECTION - 1)


def partition(visible, *, rescan=False):
    """Candidate order and the position of its short block are runtime values."""
    blocks = (visible + 7) // 8
    if rescan:
        blocks = min(blocks, 2048)
        # A candidate count below capacity can move the longest interval to any stripe.
        limit = (blocks + STRIPES - 1) // STRIPES
        return tuple(Stripe(0, limit, 8 * limit) for _ in range(STRIPES))
    starts = [blocks * s // STRIPES for s in range(STRIPES + 1)]
    return tuple(Stripe(a, b, min(visible, 8 * b) - 8 * a) for a, b in zip(starts[:-1], starts[1:], strict=True))


def lane_count(n, lane):
    return min(128, max(0, n - 128 * (lane - 1)))


def _assign(slots, counts, local, merge, stripe):
    """Put the largest remaining position ranges at the local cache replicas."""
    available = set(slots) - {merge}
    resident = local & available
    ranked = sorted(
        (s for s in range(STRIPES) if s != stripe),
        key=lambda s: (-counts[s], slots[s] not in resident, s),
    )
    selected = set(ranked[: len(resident)])
    places = {stripe: merge}
    for s in ranked:
        if slots[s] in available and (s in selected) == (slots[s] in resident):
            places[s] = slots[s]
            available.remove(slots[s])
    for s in ranked:
        if s not in places:
            target = min(available & resident if s in selected else available - resident)
            places[s] = target
            available.remove(target)
    return tuple(places[s] for s in range(STRIPES))


def choose_sites(slots, fragments, cache_sites, *, pinned, receivers=None, fixed_receivers=False):
    """Minimize combined split-cache, ID, merge and terminal-return payloads."""
    root = slots[0]
    counts = tuple(f.rows for f in fragments)
    n = min(512, sum(counts))
    widths = tuple(lane_count(n, lane) for lane in range(1, 5))
    options = []
    for merge in slots:
        sources = {merge, root}
        link = (merge != root) * (4 + 4 * n)
        if receivers is not None:
            if fixed_receivers:
                saved = sum(
                    width
                    for lane, width in enumerate(widths, 1)
                    if sources.intersection((receivers[lane], receivers[lane + 5]))
                )
            else:
                saved = sum(widths[: len(sources.intersection(receivers))])
            link += 4 * (n - saved)
        assignments = (
            (slots,) if pinned else (_assign(slots, counts, cache_sites, merge, stripe) for stripe in range(STRIPES))
        )
        for assignment in assignments:
            traffic = sum(
                68 * f.rows * (x not in cache_sites) + 6 * f.take * (x != merge)
                for x, f in zip(assignment, fragments, strict=True)
            )
            moved = sum(a != b for a, b in zip(assignment, slots, strict=True))
            options.append((traffic + link, merge != root, merge, moved, assignment))
    _, _, merge, _, assignment = min(options)
    return assignment, merge


@dataclass
class Frame:
    token: int
    stripe: int
    flags: int
    visible: int
    fragment: Stripe
    sites: tuple
    merge: int
    root: int
    total: int
    page_start: int
    page_count: int
    cache_rows: int
    block_capacity: int
    slots: dict = field(default_factory=dict)
    length: int = 0
    capacity: int = 0
    tail: int = 0

    @property
    def site(self):
        return self.sites[self.stripe]

    @property
    def count(self):
        return min(512, self.visible)

    def reserve(self, name, size, alignment=1):
        if size:
            pos = align(self.length, alignment)
            self.slots[name] = pos, size
            self.length = pos + size

    def offset(self, name):
        return self.slots[name][0] if name in self.slots else ABSENT

    def finish(self, bound):
        if bound:
            self.capacity = next(size for size in SCRATCH_BYTES if size >= bound)
            self.length = align(self.length, 128) + SCRATCH_BYTES[self.capacity] + 384

    def locate_scratch(self, base):
        if self.capacity:
            size = SCRATCH_BYTES[self.capacity]
            pos = align(base + self.length - size - 384) - base
            if pos < 0 or pos + size > self.length:
                raise ValueError("aligned Scan scratch exceeds its actual allocation")
            self.slots["scratch"] = pos, size

    def words(self, stride):
        if self.length == 16:
            return self.token, self.stripe, self.flags, self.visible
        off = self.offset
        f = self.fragment
        return (
            self.token,
            self.stripe,
            self.flags,
            self.visible,
            f.first,
            f.end,
            f.rows,
            f.take,
            self.count,
            self.page_start,
            self.page_count,
            self.cache_rows,
            stride,
            off("cache"),
            off("scores"),
            off("ids"),
            off("values"),
            off("codes"),
            off("scales"),
            off("summaries"),
            self.slots.get("summaries", (0, 0))[1] // 40,
            off("return"),
            off("compact_ids"),
            off("compact_scores"),
            off("scratch"),
            self.capacity,
            off("header"),
            self.total,
            self.sites.index(self.merge),
            self.sites.index(self.root),
            off("block"),
            self.block_capacity,
        )
