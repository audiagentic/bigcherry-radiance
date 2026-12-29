# Header-only policy and Scheduler-private observation helpers, compiled by the core.
# PUBLIC propagates the policy include to the native config/scheduler tests.
target_include_directories(rad_core PUBLIC "${CMAKE_CURRENT_LIST_DIR}")
