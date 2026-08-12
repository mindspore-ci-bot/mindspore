  ProfileTrackerTask();
  ${check_expression}
#ifdef ENABLE_LAZY_SCHEDULER
  PyBoostUtils::ReplayDispatchContextGuard replay_dispatch_context_guard(get_op(), ${call_args});
  if (PyBoostUtils::IsReplayCaptureActive()) {
    replay_dispatch_context_guard.SetCompactReplayTaskFactory(
      [op = get_op(), ${call_args}]() {
        auto replay_op = PyBoostUtils::CloneCustomReplayOp(op);
        auto replay_args = PyBoostUtils::CloneCustomReplayArguments(
          replay_op->device_context(), replay_op->stream_id(), ${call_args});
        std::apply(
          [&replay_op](const auto &...args) {
            PyBoostUtils::ReplayDispatchContextGuard compact_replay_context_guard(replay_op, args...);
            ${customize_func}(replay_op, args...);
          }, replay_args);
      });
  }
#endif
  ${customize_func}(get_op(), ${call_args});
  get_op()->CreateOutputSimpleInfo();
  ProfileTrackerInput(${call_args});
  ProfileTrackerOutput(${return_values});
  return ${return_values};
