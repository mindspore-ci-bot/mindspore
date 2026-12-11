  ProfileTrackerTask();
  ${check_expression}
#ifdef ENABLE_DYGE
  PyBoostUtils::ReplayDispatchContextGuard replay_dispatch_context_guard(get_op(), ${call_args});
#endif
  ${customize_func}(get_op(), ${call_args});
  get_op()->CreateOutputSimpleInfo();
  ProfileTrackerInput(${call_args});
  ProfileTrackerOutput(${return_values});
  return ${return_values};
