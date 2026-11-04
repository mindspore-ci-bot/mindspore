mindspore.ops.lgamma
=====================

.. py:function:: mindspore.ops.lgamma(input)

    计算输入绝对值的gamma函数的自然对数。

    .. math::
        \text{out}_{i} = \ln \Gamma(|\text{input}_{i}|)

    参数：
        - **input** (Tensor) - 输入Tensor，数据类型是float16、float32或float64。在CPU上还支持int32。

    返回：
        Tensor，当 `input` 的数据类型为int32时，输出的数据类型为float32；否则与 `input` 相同。

    异常：
        - **TypeError** - `input` 不是Tensor。
        - **TypeError** - 当前平台不支持 `input` 的数据类型。
