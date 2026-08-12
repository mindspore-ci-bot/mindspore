MS_LOG(DEBUG) << op_name() << " call start";
InferOutput(${call_args});
// ValueTuple to std::vector
${value_tuple_convert}
// Convert ValuePtr to c++ scalar
${const_number_convert}

auto op = get_op();
${create_input_address}
${inplace_process}

PyBoostUtils::PrepareOpOutputs(device_context_, op->stream_id(), outputs_);
ProfileTrackerTask();

// Async
#ifdef ENABLE_LAZY_SCHEDULER
auto device_task = std::make_shared<runtime::PyBoostDeviceTask>(
  [op, ${real_call_args}]() {
    MS_LOG(DEBUG) << "Run device task " << op_name() << " start";
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
    // Malloc for input tensors
    ${malloc_inputs}
    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(device_context, outputs);
    ${get_cube_math_type}
    LAUNCH_ACLNN(${aclnn_name}, device_context, op->stream_id(), ${real_call_args}${outputs}${cube_math_type});
    MS_LOG(DEBUG) << "Run device task " << op_name() << " end";
  });
if (PyBoostUtils::NeedBuildDispatchMeta()) {
  auto dispatch_meta = PyBoostUtils::BuildDispatchMeta(
    op->primitive(), outputs_, op->device_context(), op->stream_id(),
    [op](size_t stream_id) { op->set_stream_id(stream_id); }, ${call_args});
  device_task->set_dispatch_meta(dispatch_meta);
  if (PyBoostUtils::NeedCompactReplayTask(dispatch_meta)) {
    auto replay_op = PyBoostUtils::CloneReplayOp(op);
    auto replay_args = PyBoostUtils::CloneReplayArguments(${real_call_args});
    auto replay_dispatch_meta = std::apply(
      [&dispatch_meta, &replay_op](const auto &...args) {
        return PyBoostUtils::BuildReplayDispatchMeta(dispatch_meta, replay_op, args...);
      }, replay_args);
    if (replay_dispatch_meta.backend_replay_supported) {
      device_task->SetReplayRunFunc(
        [op = std::move(replay_op), replay_args = std::move(replay_args)]() {
          const auto &[${real_call_args}] = replay_args;
          MS_LOG(DEBUG) << "Run compact replay device task " << op_name() << " start";
          auto device_context = op->device_context();
          const auto &outputs = op->outputs();
          // Malloc for compact replay input tensors
          ${malloc_inputs}
          // Malloc for compact replay output tensors
          PyBoostUtils::MallocOpOutputs(device_context, outputs);
          ${get_cube_math_type}
          LAUNCH_ACLNN(${aclnn_name}, device_context, op->stream_id(), ${real_call_args}${outputs}${cube_math_type});
          MS_LOG(DEBUG) << "Run compact replay device task " << op_name() << " end";
        }, std::move(replay_dispatch_meta));
    }
  }
}
PyBoostUtils::DispatchRun(device_task);
#else
PyBoostUtils::DispatchRun(
std::make_shared<runtime::PyBoostDeviceTask>(
  [op, ${real_call_args}]() {
    MS_LOG(DEBUG) << "Run device task " << op_name() << " end";
    auto device_context = op->device_context();
    const auto &outputs = op->outputs();
    // Malloc for input tensors
    ${malloc_inputs}
    // Malloc for output tensors
    PyBoostUtils::MallocOpOutputs(device_context, outputs);
    ${get_cube_math_type}
    LAUNCH_ACLNN(${aclnn_name}, device_context, op->stream_id(), ${real_call_args}${outputs}${cube_math_type});
    MS_LOG(DEBUG) << "Run device task " << op_name() << " end";
  }
)
);
#endif
op->CreateOutputSimpleInfo();
ProfileTrackerInput(${call_args});
ProfileTrackerOutput(${return_values});
return ${return_values};
