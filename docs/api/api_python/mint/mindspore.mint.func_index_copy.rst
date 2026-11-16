mindspore.mint.index_copy
=========================

.. py:function:: mindspore.mint.index_copy(input, dim, index, source) -> Tensor

    沿 `dim` 维，将 `source` 的切片复制到 `input` 中由 `index` 指定的位置，并返回新的张量。对于每个 ``i``，输出中位置 ``index[i]`` 的切片取自 `source` 的第 ``i`` 个切片；未指定的位置保留 `input` 的值。

    当 `index` 含有重复值时，重复位置最终采用哪个源切片不保证确定。

    .. note::
        在 Ascend 910B 和 CANN 9.0 环境中，对 float64 类型的 `input` 求梯度可能失败，
        因为反向所用的 IndexFill 后端不支持 float64。

    .. warning::
        这是一个实验性 API，后续可能修改或删除。

    参数：
        - **input** (Tensor) - 输入张量。
        - **dim** (int) - 复制所在的维度，支持负数。
        - **index** (Tensor) - 数据类型为 int32 或 int64 的零维或一维索引张量。索引值须位于 ``[0, input.shape[dim])``。
        - **source** (Tensor) - 待复制的张量。数据类型须与 `input` 相同。通常两者维度数相同，且第 `dim` 维大小须等于索引数量，其余维度大小须匹配；当只向一维 `input` 复制一个元素时，也可使用标量 `source`。

    返回：
        Tensor，与 `input` 形状和数据类型相同的新张量。

    异常：
        - **TypeError** - `input`、`index` 或 `source` 不是 Tensor，或者 `dim` 不是 int。
        - **ValueError** - `dim` 或索引值越界，或者输入形状不满足复制要求。

    支持平台：
        ``Ascend``

    样例：
        >>> import mindspore as ms
        >>> from mindspore import Tensor, mint
        >>> input = Tensor([[1., 2., 3.], [4., 5., 6.]], ms.float32)
        >>> index = Tensor([0, 2], ms.int64)
        >>> source = Tensor([[7., 8.], [9., 10.]], ms.float32)
        >>> output = mint.index_copy(input, 1, index, source)
        >>> print(output)
        [[ 7.  2.  8.]
         [ 9.  5. 10.]]
