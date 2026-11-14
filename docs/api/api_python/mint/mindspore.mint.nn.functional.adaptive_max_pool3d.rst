mindspore.mint.nn.functional.adaptive_max_pool3d
================================================

.. py:function:: mindspore.mint.nn.functional.adaptive_max_pool3d(input, output_size, return_indices=False)

    对多平面输入信号进行三维自适应最大池化，保留批次和通道维度，输出空间尺寸由 `output_size` 指定为
    :math:`(D_{out}, H_{out}, W_{out})`。

    对于大小为 :math:`I` 的输入轴和大小为 :math:`O` 的输出轴，输出位置 :math:`i` 对应的输入区间为
    :math:`[s_i, e_i)`，其中：

    .. math::

        s_i = \left\lfloor \frac{iI}{O} \right\rfloor, \qquad
        e_i = \left\lceil \frac{(i + 1)I}{O} \right\rceil, \qquad 0 \le i < O.

    每个输出元素为深度、高度和宽度三个轴对应区间组成的输入区域中的最大值。

    .. versionadded:: 3.0.0beta

    .. note::
        Ascend上不支持float64输入，且不回退到CPU计算。

    参数：
        - **input** (Tensor) - 形状为 :math:`(C, D, H, W)` 或 :math:`(N, C, D, H, W)` 的输入，支持float16、float32和bfloat16。
        - **output_size** (Union[int, tuple, list]) - 输出空间尺寸 :math:`(D_{out}, H_{out}, W_{out})`。整数应用于三个空间维度；tuple或list必须包含三个元素，每个元素为非负整数或 ``None`` 。 ``None`` 保留对应输入维度。
        - **return_indices** (bool，可选) - 是否同时返回最大值的展平索引。默认值： ``False`` 。

    返回：
        Tensor或Tensor组成的元组。 `return_indices` 为 ``False`` 时，返回池化结果，数据类型与 `input` 相同，
        shape为 :math:`(C, D_{out}, H_{out}, W_{out})` 或 :math:`(N, C, D_{out}, H_{out}, W_{out})`，维度数与输入一致。

        `return_indices` 为 ``True`` 时，返回包含以下元素的元组：

        1. **output** (Tensor) - 上述池化结果。
        2. **indices** (Tensor) - 最大值索引，shape与 `output` 相同。索引按输入空间体积展平为 :math:`d H W + h W + w`。
           Ascend950上的索引类型为int64，较早支持的Ascend设备上为int32。

    异常：
        - **TypeError** - 输入的数据类型为float64，或输出尺寸元素既不是整数也不是 ``None`` 。
        - **ValueError** - 输入不是4维或5维， `output_size` 既不是整数也不是包含三个元素的tuple/list，
          输出尺寸为负数，或输入除第一维以外的维度存在空维度。

    样例：

    .. code-block:: python

        >>> import mindspore as ms
        >>> import numpy as np
        >>> from mindspore import Tensor, mint
        >>> x = Tensor(np.arange(24).reshape(1, 1, 2, 3, 4), ms.float32)
        >>> output, indices = mint.nn.functional.adaptive_max_pool3d(x, 1, return_indices=True)
        >>> print(output.asnumpy())
        [[[[[23.]]]]]
        >>> print(indices.asnumpy())
        [[[[[23]]]]]
