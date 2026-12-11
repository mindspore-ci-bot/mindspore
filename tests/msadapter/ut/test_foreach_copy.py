# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Host-only contract tests; no entity Tensor in-place operators are executed."""
# The underscore-prefixed compatibility API is the interface under test.
# pylint: disable=protected-access

from unittest.mock import Mock

import pytest

from mindspore import msadapter as msa
import torch  # pylint: disable=wrong-import-order  # Activate the Adapter proxy first.


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("non_blocking", [False, True])
def test_foreach_copy_forwarding_and_identity(container, non_blocking):
    """
    Feature: Adapter foreach copy.
    Description: Copy two mock tensor pairs through the torch proxy.
    Expectation: Each copy receives its source and flag; the original sequence is returned.
    """
    destinations = container(Mock(spec=msa.Tensor) for _ in range(2))
    sources = container(Mock(spec=msa.Tensor) for _ in range(2))
    assert torch._foreach_copy_ is msa._foreach_copy_
    assert torch._foreach_copy_(destinations, sources, non_blocking) is destinations
    for destination, source in zip(destinations, sources):
        destination.copy_.assert_called_once_with(source, non_blocking=non_blocking)


@pytest.mark.parametrize(
    "invalid", ["destination", "source", "element", "destination_element", "flag", "empty", "length"])
def test_foreach_copy_rejects_invalid_lists_before_writes(invalid):
    """
    Feature: Adapter foreach copy validation.
    Description: Supply invalid containers, elements, a flag, empty lists or unequal lengths.
    Expectation: A descriptive error is raised before copying any tensor.
    """
    destination = Mock(spec=msa.Tensor)
    source = Mock(spec=msa.Tensor)
    destinations, sources, flag = [destination], [source], False
    error, message = TypeError, "must be"
    if invalid == "destination":
        destinations = destination
    elif invalid == "source":
        sources = iter(sources)
    elif invalid == "element":
        destinations, sources = [destination, destination], [source, None]
    elif invalid == "destination_element":
        destinations, sources = [destination, None], [source, source]
    elif invalid == "flag":
        flag = 1
    elif invalid == "empty":
        sources = []
        error, message = RuntimeError, "at least one"
    else:
        sources.append(source)
        error, message = RuntimeError, "same number"
    with pytest.raises(error, match=message):
        msa._foreach_copy_(destinations, sources, non_blocking=flag)
    destination.copy_.assert_not_called()


def test_foreach_copy_propagates_copy_failure():
    """
    Feature: Adapter foreach copy failure propagation.
    Description: The first tensor copy fails with an underlying operator error.
    Expectation: The error reaches the caller and subsequent copies are not executed.
    """
    destinations = [Mock(spec=msa.Tensor), Mock(spec=msa.Tensor)]
    sources = [Mock(spec=msa.Tensor), Mock(spec=msa.Tensor)]
    destinations[0].copy_.side_effect = RuntimeError("copy failed")
    with pytest.raises(RuntimeError, match="copy failed"):
        msa._foreach_copy_(destinations, sources)
    destinations[0].copy_.assert_called_once_with(sources[0], non_blocking=False)
    destinations[1].copy_.assert_not_called()
