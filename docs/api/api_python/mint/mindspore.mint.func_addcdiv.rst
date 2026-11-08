mindspore.mint.addcdiv
===========================

.. py:function:: mindspore.mint.addcdiv(input, tensor1, tensor2, *, value=1)

    执行 `tensor1` `tensor2` 的逐元素除法，将结果乘以标量值 `value` ，并将其添加到 `input` 中。

    三个输入Tensor的shape必须可以广播到共同的shape。

    .. math::

        y[i] = input[i] + value * (tensor1[i] / tensor2[i])

    .. warning::
        这是一个实验性API，后续可能修改或删除。

    参数：
        - **input** (Tensor) - 要添加的Tensor。
        - **tensor1** (Tensor) - 分子Tensor。
        - **tensor2** (Tensor) - 分母Tensor。

    关键字参数：
        - **value** (Number，可选) - tensor1 / tensor2的乘数。默认值：``1``。

    返回：
        Tensor，shape为 `input` 、 `tensor1` 和 `tensor2` 广播后的shape，dtype由这三个Tensor的类型提升决定。
        零维浮点Tensor不会提升非零维浮点Tensor的dtype。标量 `value` 不参与类型提升。

    异常：
        - **TypeError** - 如果 `tensor1` 、 `tensor2`、 `input` 不是Tensor。
        - **ValueError** - 如果 `input` 、 `tensor1` 和 `tensor2` 的shape无法广播到共同的shape。
