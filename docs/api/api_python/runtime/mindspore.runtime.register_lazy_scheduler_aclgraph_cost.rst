mindspore.runtime.register_lazy_scheduler_aclgraph_cost
=======================================================

.. py:function:: mindspore.runtime.register_lazy_scheduler_aclgraph_cost(launch_us, prepare_us_per_op=0.0, min_ops=2, min_savings_us=0.0)

    注册 ACLGraph 重放的估算开销，供 LazyScheduler 在推理时选择适合的区域。

    参数：
        - **launch_us** (float) - 一次 ACLGraph 启动的耗时，单位为微秒。
        - **prepare_us_per_op** (float，可选) - 区域内每个算子的准备耗时，单位为微秒，默认为 ``0.0``。
        - **min_ops** (int，可选) - 区域最少包含的算子数，默认为 ``2``。
        - **min_savings_us** (float，可选) - 使用 ACLGraph 所需的最低预计节省时间，单位为微秒，默认为 ``0.0``。
