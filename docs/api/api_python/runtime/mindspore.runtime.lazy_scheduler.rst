mindspore.runtime.lazy_scheduler
================================

.. py:function:: mindspore.runtime.lazy_scheduler(window_size=64, verbose=False, enable_aclgraph=False, enable_reorder=None, plan_cache_size=4, plan_cache_budget_mb=512.0, dynamic_shape_policy="frontend", replay_level="auto", enable_symint=False, reorder_order=None, retain_device_buffers=False, device_dispatch="queued")

    创建 Ascend PyNative 模式的算子调度和重放控制器。构建 MindSpore 时需设置 ``ENABLE_DYGE=ON``。

    调用 ``capture(fn, *args, **kwargs)`` 会执行一次函数并记录可重放的任务。调用 ``replay()`` 会校验输入并执行计划。
    训练时应将前向、梯度计算和优化器更新放在同一函数中。首次捕获会更新一次参数。
    对于相同形状的新 minibatch，可将新值复制到已捕获的输入 Tensor 中，再调用重放。
    每次重放复用输出 Tensor，记录 loss 时请及时读取标量值。

    参数：
        - **window_size** (int，可选) - 调度窗口大小，默认为 ``64``。
        - **verbose** (bool，可选) - 输出调度日志，默认为 ``False``。
        - **enable_aclgraph** (bool，可选) - 允许将满足条件的推理区域转换为 ACLGraph，默认为 ``False``。
        - **enable_reorder** (bool，可选) - 是否按依赖关系重新调度算子。设为 ``False`` 时保留原有顺序，默认 ``None`` 沿用窗口策略。
        - **plan_cache_size** (int，可选) - 最多缓存的计划数量，默认为 ``4``。
        - **plan_cache_budget_mb** (float，可选) - 计划缓存的估算容量上限，单位为 MiB，默认为 ``512.0``。
        - **dynamic_shape_policy** (str，可选) - 默认 ``"frontend"`` 会尝试复用兼容的计划；``"specialize"`` 按具体形状捕获计划。
        - **replay_level** (str，可选) - 默认 ``"auto"`` 选择校验通过的最深重放层级；``"frontend"`` 使用 Frontend 重放。
        - **enable_symint** (bool，可选) - 推理时记录受支持的符号形状表达式，默认为 ``False``。
        - **reorder_order** (list[int] 或 tuple[int]，可选) - 静态推理使用的显式算子排列，须通过依赖校验，默认为 ``None``。
        - **retain_device_buffers** (bool，可选) - 为符合条件的静态推理计划保留中间缓冲区，默认为 ``False``。
        - **device_dispatch** (str，可选) - 后端任务的提交方式。默认 ``"queued"`` 使用后端队列；``"inline"`` 和 ``"streamed"`` 需要启用缓冲区保留。

    返回：
        调度控制器，提供 ``capture``、``replay``、``capture_report``、``timing_stats`` 和 ``clear_plan_cache`` 等方法。
