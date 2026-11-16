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
"""Membership comparison for the mint API."""

from numbers import Number

from mindspore.common.tensor import Tensor
from mindspore.ops.auto_generate import isin as isin_op
from mindspore.ops.auto_generate import isin_scalar_tensor, isin_tensor_scalar


def _isin_inputs(args, kwargs):
    """Select the three isin input overloads and their public keyword names."""
    if len(args) == 2 and not kwargs:
        return args[0], args[1]
    if len(args) == 1 and len(kwargs) == 1:
        if "test_elements" in kwargs:
            tests = kwargs["test_elements"]
            if isinstance(tests, Tensor):
                return args[0], tests
        if "test_element" in kwargs and isinstance(args[0], Tensor):
            tests = kwargs["test_element"]
            if isinstance(tests, Number):
                return args[0], tests
    if not args and len(kwargs) == 2:
        if "elements" in kwargs and "test_elements" in kwargs:
            if isinstance(kwargs["elements"], Tensor) and isinstance(kwargs["test_elements"], Tensor):
                return kwargs["elements"], kwargs["test_elements"]
        if "element" in kwargs and "test_elements" in kwargs:
            if isinstance(kwargs["element"], Number) and isinstance(kwargs["test_elements"], Tensor):
                return kwargs["element"], kwargs["test_elements"]
        if "elements" in kwargs and "test_element" in kwargs:
            if isinstance(kwargs["elements"], Tensor) and isinstance(kwargs["test_element"], Number):
                return kwargs["elements"], kwargs["test_element"]
    raise TypeError("For 'mint.isin', expected (elements, test_elements), (element, test_elements), "
                    "or (elements, test_element), with at least one Tensor input.")


def isin(*args, assume_unique=False, invert=False, **kwargs):
    r"""Test whether each value of ``elements`` occurs in ``test_elements``.

    Args:
        elements (Union[Tensor, Number]): Values to look up. At least one input must be a Tensor.
        test_elements (Union[Tensor, Number]): Values to search.

    Keyword Args:
        assume_unique (bool, optional): Assume that both inputs contain unique values. Default: ``False``.
        invert (bool, optional): Return the complement of the membership result. Default: ``False``.

    Note:
        On Ascend, this interface is supported in PyNative mode only.

        The input overloads are ``(elements, test_elements)`` for two Tensors,
        ``(element, test_elements)`` for a Number and a Tensor, and
        ``(elements, test_element)`` for a Tensor and a Number. When passing a scalar
        input by keyword, use ``element`` or ``test_element`` respectively.

    Returns:
        Tensor, a bool tensor with the same shape as ``elements``, or a zero-dimensional
        bool tensor when the first input is a Number.

    Raises:
        TypeError: If neither input is a Tensor or an argument has an invalid type.
        RuntimeError: If both inputs are Tensors on different devices.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore
        >>> from mindspore import mint
        >>> x = mindspore.tensor([1, 2, 3], mindspore.float16)
        >>> y = mindspore.tensor([3, 4, 5], mindspore.float32)
        >>> print(mint.isin(x, y))
        [False False  True]
    """
    elements, test_elements = _isin_inputs(args, kwargs)
    if not isinstance(elements, Tensor) and not isinstance(test_elements, Tensor):
        raise TypeError("For 'mint.isin', at least one input must be a Tensor.")
    if not isinstance(elements, (Tensor, Number)) or not isinstance(test_elements, (Tensor, Number)):
        raise TypeError("For 'mint.isin', inputs must be tensors or numbers.")
    if not isinstance(assume_unique, bool) or not isinstance(invert, bool):
        raise TypeError("For 'mint.isin', assume_unique and invert must be bool.")
    if (isinstance(elements, Tensor) and isinstance(test_elements, Tensor)
            and elements.device != test_elements.device):
        raise RuntimeError("For 'mint.isin', elements and test_elements must be on the same device.")

    if not isinstance(elements, Tensor):
        return isin_scalar_tensor(elements, test_elements, assume_unique, invert)
    if not isinstance(test_elements, Tensor):
        return isin_tensor_scalar(elements, test_elements, assume_unique, invert)

    return isin_op(elements, test_elements, assume_unique, invert)
