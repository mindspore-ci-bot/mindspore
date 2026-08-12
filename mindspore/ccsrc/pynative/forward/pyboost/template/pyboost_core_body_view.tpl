PyObject* ${func_name}_OP(const PrimitivePtr &prim, const std::vector<ops::OP_DTYPE>& source_type, ${input_args}) {
  MS_LOG(DEBUG) << "Run ${func_name} start";
  auto py_output = tensor::MakeTuple<tensor::TensorWrapper, ${output_num}, true>();
  auto promises = tensor::TransformPromise(py_output);
#ifdef ENABLE_LAZY_SCHEDULER
  auto op_run_info = PyNativeAlgo::PyBoost::Init_Pyboost(prim);
  op_run_info->source_type = source_type;
  PyNativeAlgo::PyBoost::PrepareLazySchedulerNode(op_run_info, promises, ${op_args});
  auto run_task = [${op_args}, promises](const PyboostOpRunInfoPtr &op_run_info) {
    PyNativeAlgo::PyBoost::ExplicitReplayOpScopeGuard replay_scope_guard(op_run_info);
    const bool requires_grad = op_run_info->requires_grad;

    // stub tensor to tensor.
    ${convert_stub}
    kernel::pyboost::OpRunStatus::Get().set_run_info(
      kernel::pyboost::OpStatus(op_run_info->async_status.disable_mix_precision, op_run_info->device_target));
    kernel::pyboost::RequireGradGuard require_grad_guard(requires_grad);

    auto outputs = kernel::pyboost::${operator_name}(${call_args});
    tensor::SetPromise(promises, outputs);
  };
  auto set_exception_task = [promises]() {
    tensor::SetException(promises);
  };
  PyNativeAlgo::PyBoost::MaybeCaptureLazySchedulerReplayNode(op_run_info, run_task, set_exception_task);

  DispatchOp(std::make_shared<PyboostPromiseTask>(run_task, set_exception_task, op_run_info));
#else
  // AsyncStatus
  const auto &pynative_executor = pynative::PyNativeAlgo::Common::GetPyNativeExecutor();
  const auto& forward_executor = pynative_executor->forward_executor();
  const auto &device_target = forward_executor->GetCurrentDeviceTarget(prim);
  bool requires_grad = pynative::GradState::Get().RequiresGrad();

  DispatchOp(
    std::make_shared<ViewPyboostPromiseTask>(
      [${op_args}, promises, requires_grad, device_target]() {

        // stub tensor to tensor.
        ${convert_stub}
        kernel::pyboost::OpRunStatus::Get().set_run_info(
          kernel::pyboost::OpStatus(true, device_target));
        kernel::pyboost::RequireGradGuard require_grad_guard(requires_grad);

        auto outputs = kernel::pyboost::${operator_name}(${call_args});

        tensor::SetPromise(promises, outputs);
      },
      [promises]() { tensor::SetException(promises); }));
#endif

  MS_LOG(DEBUG) << "Run ${func_name} end";
  return tensor::TransformOutput(py_output);
}
