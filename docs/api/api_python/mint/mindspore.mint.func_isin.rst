mindspore.mint.isin
===================

.. py:function:: mindspore.mint.isin(elements, test_elements, *, assume_unique=False, invert=False)

    判断 ``elements`` 的每个值是否存在于 ``test_elements`` 中。
    当两个输入都是Tensor时，它们必须位于同一设备。

    .. note::
        Ascend平台仅支持PyNative模式。

        支持三个输入重载：两个Tensor的 ``(elements, test_elements)``、
        Number与Tensor的 ``(element, test_elements)``，以及Tensor与Number的
        ``(elements, test_element)``。通过关键字传入标量时，
        请分别使用 ``element`` 或 ``test_element``。

    参数：
        - **elements** (Union[Tensor, Number]) - 待判断的值。两个输入至少有一个是Tensor。
        - **test_elements** (Union[Tensor, Number]) - 用于查找的值。

    关键字参数：
        - **assume_unique** (bool，可选) - 是否假定两个输入的值均不重复。默认 ``False``。
        - **invert** (bool，可选) - 是否返回集合判断结果的补集。默认 ``False``。

    返回：
        Tensor，bool类型，形状与 ``elements`` 相同。当第一个输入为Number时，返回零维bool Tensor。

    异常：
        - **TypeError** - 两个输入都不是Tensor，或者参数类型无效。
        - **RuntimeError** - 两个Tensor输入位于不同设备。

    支持平台：
        ``Ascend``

    样例：
        >>> import mindspore
        >>> from mindspore import mint
        >>> x = mindspore.tensor([1, 2, 3], mindspore.float16)
        >>> y = mindspore.tensor([3, 4, 5], mindspore.float32)
        >>> print(mint.isin(x, y))
        [False False  True]
