mindspore.mint.view_as_complex
==============================

.. py:function:: mindspore.mint.view_as_complex(input) -> Tensor

    将实数张量末维的两个元素分别解释为复数的实部和虚部，返回与输入共享存储的复数视图。

    .. note::
        仅支持 Ascend PyNative 模式。输入须为 float32 或 float64，至少有一维，末维长度为 2、步长为 1；存储偏移量须能被 2 整除。其他维度的步长须能被 2 整除，但长度为 1 的维度不受此限制。不支持 float16。

    参数：
        - **input** (Tensor) - 待解释的实数张量，类型为 float32 或 float64，形状为 :math:`(*, 2)`。

    返回：
        Tensor，删除输入的末维。float32 输入返回 complex64，float64 输入返回 complex128。

    异常：
        - **TypeError** - 输入类型不是 float32 或 float64。
        - **ValueError** - 输入形状、步长或存储偏移量不满足视图要求。

    样例：
        >>> import mindspore as ms
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        >>> x = Tensor([[1.0, 2.0], [3.0, 4.0]], ms.float32)
        >>> y = mint.view_as_complex(x)
        >>> print(y.shape)
        (2,)
        >>> print(y.dtype)
        Complex64
