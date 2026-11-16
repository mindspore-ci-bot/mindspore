mindspore.mint.nn.functional.scaled_dot_product_attention
=========================================================

.. py:function:: mindspore.mint.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, enable_gqa=False)

    计算缩放点积注意力。分数为 :math:`QK^T \times scale`，经过掩码、Softmax 和 Dropout 后乘以 :math:`V`。
    布尔掩码中 ``True`` 表示保留；浮点掩码直接加到分数上。非零 ``dropout_p`` 总是应用丢弃。

    支持 Ascend 910B 和 Ascend 950 的 PyNative 模式，提供查询、键、值及浮点掩码的一阶梯度。

    参数：
        - **query** (Tensor) - 查询张量，shape 为 :math:`(*, H_q, L, D)`，dtype 为 float16、bfloat16 或 float32。至少二维；数学分支广播前导维度。
        - **key** (Tensor) - 键张量，shape 为 :math:`(*, H_k, S, D)`，dtype 与 `query` 相同。
        - **value** (Tensor) - 值张量，shape 为 :math:`(*, H_v, S, D_v)`，dtype 与 `query` 相同。
        - **attn_mask** (Tensor，可选) - 可广播的布尔保留掩码，或 dtype 与 `query` 相同的加性掩码。默认值： ``None`` 。
        - **dropout_p** (float，可选) - 丢弃概率，范围为 [0, 1]；融合分支要求小于 1。默认值： ``0.0`` 。
        - **is_causal** (bool，可选) - 使用下三角因果掩码，不可与 `attn_mask` 同时使用。默认值： ``False`` 。

    关键字参数：
        - **scale** (float，可选) - 分数缩放系数。默认值： ``None`` ，即 :math:`1/\sqrt{D}` 。
        - **enable_gqa** (bool，可选) - 数学分支中将键和值的注意力头扩展到查询头数。启用时，查询、键和值均须至少三维。默认值： ``False`` 。

    返回：
        Tensor，注意力结果，shape 为 :math:`(*, H_q, L, D_v)`，dtype 与 `query` 相同。

    异常：
        - **TypeError** - 输入张量或参数类型不符合要求。
        - **ValueError** - 维度、丢弃概率或掩码与因果选项不符合要求。
        - **IndexError** - `enable_gqa` 为 ``True`` 且输入为二维Tensor。

    支持平台：
        ``Ascend``

    样例：
        >>> import mindspore as ms
        >>> from mindspore import Tensor, mint
        >>> q = Tensor([[[[1.0, 0.0]]]], ms.float32)
        >>> output = mint.nn.functional.scaled_dot_product_attention(q, q, q)
        >>> print(output.shape)
        (1, 1, 1, 2)
