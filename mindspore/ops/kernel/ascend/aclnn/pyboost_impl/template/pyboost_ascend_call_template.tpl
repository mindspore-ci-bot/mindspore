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
#ifdef ENABLE_DYGE
PyBoostUtils::ReplayDispatchContextGuard replay_dispatch_context_guard(op, ${call_args});
#endif
DispatchOpTask(
  op, [](const auto &op, ${launch_parameters}) {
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
  }, ${real_call_args});
op->CreateOutputSimpleInfo();
ProfileTrackerInput(${call_args});
ProfileTrackerOutput(${return_values});
return ${return_values};
