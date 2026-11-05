mindspore.mint.cumsum
======================

.. py:function:: mindspore.mint.cumsum(input, dim, *, dtype=None)

    返回tensor在指定维度上累积的元素和。

    .. math::

        y_i = x_1 + x_2 + x_3 + ... + x_i

    参数：
        - **input** (Tensor) - 输入tensor。
        - **dim** (int) - 指定计算维度，取值范围为 [-rank(input), rank(input))。对于零维输入，可取 0 或 -1。

    关键字参数：
        - **dtype** (:class:`mindspore.dtype`, 可选) - 累加及返回的数据类型。如果指定，输入在累加前转换为此类型。
          如果为 ``None``，布尔和整数输入的输出类型为 ``mindspore.int64``，其他输入保持原类型。默认 ``None`` 。

    返回：
        Tensor，shape与输入相同。
