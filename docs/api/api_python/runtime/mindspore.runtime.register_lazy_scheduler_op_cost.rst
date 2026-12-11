mindspore.runtime.register_lazy_scheduler_op_cost
=================================================

.. py:function:: mindspore.runtime.register_lazy_scheduler_op_cost(op_name, input_shapes, input_dtypes, cpu_us, npu_us)

    为一个 mint PyBoost 算子输入签名注册耗时，用于 LazyScheduler 调度。

    参数：
        - **op_name** (str) - 算子原语名。
        - **input_shapes** (Sequence[Sequence[int]]) - 各 Tensor 输入的形状。
        - **input_dtypes** (Sequence) - 与形状一一对应的输入数据类型。
        - **cpu_us** (float) - 主机侧耗时，单位为微秒。
        - **npu_us** (float) - 设备侧耗时，单位为微秒。
