mindspore.mint.all
==================

.. py:function:: mindspore.mint.all(input) -> Tensor

    检查是否所有元素均为 ``True``。

    参数：
        - **input** (Tensor) - 输入tensor。

    返回：
        Tensor。当 `input` 的数据类型为 ``uint8`` 时，输出的数据类型为 ``uint8``；否则为 ``bool_``。

    .. py:function:: mindspore.mint.all(input, dim=None, keepdim=False) -> Tensor
        :noindex:

    检查指定维度上是否所有元素均为 ``True``。

    参数：
        - **input** (Tensor) - 输入tensor。
        - **dim** (Union[int, tuple[int], list[int], Tensor], 可选) - 要减少的维度。如果为 ``None``，减少所有维度。
          在 Ascend 上，空 tuple 或 list 返回与输入形状相同的逐元素真值，不受 `keepdim` 影响。默认 ``None``。
        - **keepdim** (bool, 可选) - 输出tensor是否保留维度。默认 ``False`` 。

    返回：
        Tensor。当 `input` 的数据类型为 ``uint8`` 时，输出的数据类型为 ``uint8``；否则为 ``bool_``。
