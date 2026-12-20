# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Negative controls for the same physical and dependency checks used by Indexer runs."""

from types import SimpleNamespace

import pytest

from tests.st.wse.host_build_graph.dsv41.cases.common.indexer_checks import (
    ENDPOINT,
    Stage,
    check_directory,
    check_graph,
    decode,
)
from tests.st.wse.host_build_graph.dsv41.common import indexer_exchange
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint

DEVICES = (3, 1, 0, 2)


def _document(stages):
    return dict(
        runtime="host_build_graph",
        tasks=[dict(task_id=str(400 + i), kernel_ids=[s.kernel], block_num=len(s.sites)) for i, s in enumerate(stages)],
        edges=[dict(pred="400", succ="402", source="explicit"), dict(pred="401", succ="402", source="explicit")],
    )


def test_indexer_dependencies():
    stages = (Stage("idx_weights", 131, (0, 1, 2)), Stage("idx_qb", 130, (3, 4)), Stage("idx_post", 130, (5, 6)))
    control = _document(stages)
    assert check_graph(control, stages) == {"400": "idx_weights", "401": "idx_qb", "402": "idx_post"}
    for first, second in (("400", "401"), ("401", "400")):
        invalid = _document(stages)
        invalid["edges"].append(dict(pred=first, succ=second, source="explicit"))
        with pytest.raises(AssertionError, match="unexpected Indexer dependency"):
            check_graph(invalid, stages)
    with pytest.raises(AssertionError, match="missing Indexer dependencies"):
        check_graph(dict(control, edges=control["edges"][:1]), stages)
    invalid = _document(stages)
    invalid["tasks"][2]["task_id"] = "401"
    with pytest.raises(AssertionError, match="duplicate Indexer task ID"):
        check_graph(invalid, stages)
    invalid = _document(stages)
    invalid["edges"][0]["pred"] = "999"
    with pytest.raises(AssertionError, match="absent Indexer endpoint"):
        check_graph(invalid, stages)
    invalid = _document(stages)
    invalid["tasks"].append(dict(task_id="403", kernel_ids=[219], block_num=30))
    with pytest.raises(AssertionError, match="unexpected Indexer task count"):
        check_graph(invalid, stages)


def test_indexer_shared_core_orders_reuse():
    stages = (Stage("idx_weights", 131, (0, 1, 2)), Stage("idx_qb", 130, (2, 4)), Stage("idx_post", 130, (5, 6)))
    doc = _document(stages)
    with pytest.raises(AssertionError, match="missing Indexer dependencies"):
        check_graph(doc, stages)
    doc["edges"].append(dict(pred="400", succ="401", source="explicit"))
    check_graph(doc, stages)


@pytest.mark.parametrize("wrong", [13, 37])
def test_q_same_offset_wrong_core(wrong):
    record = dict(scalars=[1, 1, 130, 7, 0, 0], tensors=[dict(window=7, tag=t, offset=512) for t in (2, 0, 0)])
    assert decode(record, "idx_qb", 0, DEVICES) == Stage("idx_qb", 130, (7,))
    record["tensors"][1]["window"] = wrong
    with pytest.raises(AssertionError, match="nonlocal operand"):
        decode(record, "idx_qb", 0, DEVICES)


def _endpoint(child, core, base):
    return Endpoint(SimpleNamespace(base=base, nbytes=128), 128, child, core, DEVICES[child])


def test_indexer_directory_rejects_swapped_local_shards():
    items = (_endpoint(1, 17, 1024), _endpoint(1, 17, 2048))
    records = [ENDPOINT.pack(e.address.base, 0, e.nbytes, e.device_id, e.core, 1, 0) for e in items]
    check_directory(b"".join(records), items)
    with pytest.raises(AssertionError, match="shard order"):
        check_directory(b"".join(reversed(records)), items)


def test_indexer_transfer_requires_exact_receivers_and_members():
    src = _endpoint(0, 29, 4096)
    dst = _endpoint(2, 6, 8192)
    twin = _endpoint(2, 6, 8704)
    members = ((0, 29), (2, 6), (3, 20))
    rows, receivers, targets = indexer_exchange._layout(((src, dst, twin),), DEVICES, members)
    assert rows == ((29,), (), (6,), (20,)) and tuple(receivers) == ((2, 6),)
    assert targets == (dst, twin)
    with pytest.raises(ValueError, match="share the receiving Core"):
        indexer_exchange._layout(((src, dst, _endpoint(2, 7, 8704)),), DEVICES, members)
    with pytest.raises(ValueError, match="missing a source"):
        indexer_exchange._layout(((src, dst, twin),), DEVICES, members[1:])
    with pytest.raises(ValueError, match="ranges overlap"):
        indexer_exchange._layout(((src, src),), DEVICES, members)
