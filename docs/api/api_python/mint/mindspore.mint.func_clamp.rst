mindspore.mint.clamp
====================

.. py:function:: mindspore.mint.clamp(input, min=None, max=None) -> Tensor

    将输入tensor的值裁剪到指定的最小值和最大值之间。

    限制 :math:`input` 的范围，其最小值为 `min` ，最大值为 `max` 。

    .. math::
        out_i= \left\{
        \begin{array}{ll}
            max & \text{ if } input_i\ge max \\
            input_i & \text{ if } min \lt input_i \lt max \\
            min & \text{ if } input_i \le min \\
        \end{array}\right.

    .. note::
        - `min` 和 `max` 不能同时为 ``None``；
        - 当 `min` 为 ``None`` 、 `max` 不为 ``None`` 时，Tensor中大于 `max` 的元素会变为 `max`；
        - 当 `min` 不为 ``None`` 、 `max` 为 ``None`` 时，Tensor中小于 `min` 的元素会变为 `min`；
        - 当 `min` 大于 `max` 时，Tensor中所有元素的值会被置为 `max`；
        - `input` 、 `min` 和 `max` 的数据类型需支持类型提升。Atlas A2 上 `input` 不支持bool；浮点类型的 `input` 可使用bool上下限。

    参数：
        - **input** (Tensor) - `clamp` 的输入，类型为Tensor。支持任意维度的Tensor。
        - **min** (Union(Tensor, bool, float, int)，可选) - 指定最小值。默认值为 ``None`` 。
        - **max** (Union(Tensor, bool, float, int)，可选) - 指定最大值。默认值为 ``None`` 。

    返回：
        Tensor，表示裁剪后的Tensor。当上下限为Tensor时，其shape由 `input` 、 `min` 和 `max` 广播得到；数据类型由三者类型提升得到。同一类型类别内，非零维Tensor的类型优先于零维Tensor；当所有Tensor均为零维时，对其数据类型进行提升。

    异常：
        - **RuntimeError** - 如果 `min` 和 `max` 都为 ``None``。
        - **RuntimeError** - 如果提升后的输出类型为bool。
        - **RuntimeError** - 如果Tensor类型的 `min` 或 `max` 无法与 `input` 广播。
        - **TypeError** - 如果 `input` 的数据类型不是Tensor。
        - **TypeError** - 如果 `min` 的数据类型不为 ``None``、Tensor、bool、float或int。
        - **TypeError** - 如果 `max` 的数据类型不为 ``None``、Tensor、bool、float或int。

    样例：

        当 `input` 为浮点类型、上下限为bool时，按最终输出类型提升：

        .. code-block:: python

            >>> import mindspore
            >>> from mindspore import Tensor, mint
            >>> import numpy as np
            >>> input = Tensor(np.array([-1., 0.5, 2.]), mindspore.float32)
            >>> output = mint.clamp(input, min=False, max=True)
            >>> print(output)
            [0.  0.5 1. ]
