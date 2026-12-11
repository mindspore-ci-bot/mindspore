mindspore.runtime.register_lazy_scheduler_op_costs
==================================================

.. py:function:: mindspore.runtime.register_lazy_scheduler_op_costs(records, clear=False)

    批量注册 :func:`mindspore.runtime.register_lazy_scheduler_op_cost` 使用的算子开销记录。

    参数：
        - **records** (list[dict] 或 tuple[dict]) - 每项包含 ``op_name``、``input_shapes``、``input_dtypes``、``cpu_us`` 和 ``npu_us``。
        - **clear** (bool，可选) - 注册前清空已有记录，默认为 ``False``。
