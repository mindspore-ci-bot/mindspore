mindspore.mint.cdist
=====================

.. py:function:: mindspore.mint.cdist(x1, x2, p=2.0, compute_mode='use_mm_for_euclid_dist_if_necessary')

    计算两个tensor每对行向量之间的p-norm距离。

    .. warning::
        这是一个实验性API，后续可能修改或删除。
        在Ascend上，要求配套CANN版本为CANN8.5.0_0120及之后的版本。

    .. note::
        Ascend上支持的输入数据类型为mindspore.float16和mindspore.float32。

    参数：
        - **x1** (Tensor) - 输入tensor，shape为 :math:`(B_1, ..., B_n, P, M)`，前置批次维可省略。
        - **x2** (Tensor) - 输入tensor，shape为 :math:`(B'_1, ..., B'_m, R, M)`，与 `x1` 的数据类型一致。`x1` 和 `x2` 的前置批次维可广播，输入维度可不同，但均须至少为二维。
        - **p** (float，可选) - 计算向量对p-norm距离的P值，P >= 0。默认 ``2.0`` 。
        - **compute_mode** (str，可选) - 指定计算模式。目前设置此参数无效果。默认 ``'use_mm_for_euclid_dist_if_necessary'`` 。

    返回：
        Tensor，p-范数距离，数据类型与 `x1` 一致，前置批次维广播后shape为 :math:`(B, P, R)`。两个输入均为二维时shape为 :math:`(P, R)`。

    异常：
        - **ValueError** - `p` 是负数。
        - **ValueError** - `x1` 或 `x2` 的维度小于2。
        - **ValueError** - `x1` 和 `x2` 的批次维无法广播。
        - **ValueError** - `x1` 和 `x2` 的列数不一样。
