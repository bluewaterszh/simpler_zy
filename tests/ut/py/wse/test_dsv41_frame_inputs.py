# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Keep initialized bytes with their last real reader, including transferred allocations."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as storage
from tests.st.wse.host_build_graph.dsv41.common.deployment import FrameInputs
from tests.st.wse.host_build_graph.dsv41.common.rotation import RotationReplica


def _view(base, count):
    return Mock(address=SimpleNamespace(base=base, nbytes=count), nbytes=count)


def _write(worker, base):
    storage.begin_writes(worker, (storage.Region("replacement", (base,), 1),))


def test_frame_inputs_exclude_dynamic_gaps_and_follow_the_transferred_stack():
    batch = Mock()
    with ExitStack() as producer:
        inputs = FrameInputs(batch)
        payload, directory = _view(128, 64), _view(256, 40)
        inputs.write(payload, bytes(64))
        inputs.retain(producer, (directory,))
        batch.write.assert_called_once_with(payload, bytes(64))
        consumer = producer.pop_all()
    with consumer:
        for address in (128, 191, 256, 295):
            with pytest.raises(ValueError, match="retained fixed content reader"):
                _write(batch.worker, address)
        for address in (127, 192, 255, 296):
            _write(batch.worker, address)
    for address in (128, 191, 256, 295):
        _write(batch.worker, address)


def test_rotation_stays_immutable_after_producer_retirement():
    producer = Mock()
    reader = Mock(worker=producer.worker)
    view = _view(4096, 2048)
    coefficient = bytes(2048)
    with ExitStack() as retained:
        with ExitStack() as resources:
            producer.callback.side_effect = resources.callback
            rotation = RotationReplica(producer, view, coefficient)
            assert rotation.source(producer, coefficient) is view
            rotation.retain_initialized(retained)
        assert rotation.source(reader, coefficient) is view.tensor
        for address in (4096, 6143):
            with pytest.raises(ValueError, match="retained fixed content reader"):
                _write(reader.worker, address)
        with pytest.raises(ValueError, match="stale rotation replica"):
            rotation.source(reader, b"x" * 2048)
    with pytest.raises(ValueError, match="live initialized producer"):
        rotation.source(reader, coefficient)
    _write(reader.worker, 4096)
    with pytest.raises(ValueError, match="generation"):
        rotation.source(reader, coefficient)
