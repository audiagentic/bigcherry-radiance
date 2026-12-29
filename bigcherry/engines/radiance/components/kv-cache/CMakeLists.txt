# The host KV tier's cache methods (docs/design/radiance-kv-cache-methods.md): BigCherry's own sources, compiled into
# rad_core. The managed seam patch includes this file through BC_KV_CACHE_CMAKE (engine.toml repo-paths), so the engine
# and its tests build the same files.
target_sources(rad_core PRIVATE "${CMAKE_CURRENT_LIST_DIR}/copy_all.cpp" "${CMAKE_CURRENT_LIST_DIR}/overlap.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/registry.cpp")
# The cache and tier headers include member declarations from engine/.
# Scheduler declares its next-step queries directly in sched/scheduler.h.
target_sources(rad_core PRIVATE "${CMAKE_CURRENT_LIST_DIR}/engine/prefix_bc.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/save_view.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/engine/tier_bc.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/engine/scheduler_bc.cpp")
target_include_directories(rad_core PUBLIC "${CMAKE_CURRENT_LIST_DIR}")
if(RAD_BUILD_TESTS)
  target_compile_definitions(rad_core PRIVATE BC_KV_COUNT_VISITS)
  # The engine enables testing at the root after adding core. Register this directory too.
  enable_testing()
  add_executable(bc_kv_save_selection_test "${CMAKE_CURRENT_LIST_DIR}/tests/save_selection_test.cpp")
  target_link_libraries(bc_kv_save_selection_test PRIVATE rad_core)
  add_test(NAME bc_kv_save_selection_test COMMAND bc_kv_save_selection_test)
  add_executable(bc_kv_conversation_order_test "${CMAKE_CURRENT_LIST_DIR}/tests/conversation_order_test.cpp")
  target_link_libraries(bc_kv_conversation_order_test PRIVATE rad_core)
  add_test(NAME bc_kv_conversation_order_test COMMAND bc_kv_conversation_order_test)
  # The tier's behaviour against the recorded traces, and what it refuses a method that answers wrongly; the engine's
  # tests/CMakeLists.txt registers both.
  # The retention comparison between the methods, and the tier's step-thread cost (reports, run by hand).
  add_executable(bc_kv_cache_carousel "${CMAKE_CURRENT_LIST_DIR}/tests/carousel.cpp")
  target_link_libraries(bc_kv_cache_carousel PRIVATE rad_core)
  add_executable(bc_kv_cache_cost_bench "${CMAKE_CURRENT_LIST_DIR}/tests/cost_bench.cpp")
  target_link_libraries(bc_kv_cache_cost_bench PRIVATE rad_core)
  add_executable(bc_kv_cache_contract_test "${CMAKE_CURRENT_LIST_DIR}/tests/contract_test.cpp")
  target_link_libraries(bc_kv_cache_contract_test PRIVATE rad_core)
  add_executable(bc_kv_cache_trace_test "${CMAKE_CURRENT_LIST_DIR}/tests/trace_test.cpp")
  target_link_libraries(bc_kv_cache_trace_test PRIVATE rad_core)
  target_compile_definitions(bc_kv_cache_trace_test PRIVATE
      BC_KV_CACHE_GOLDEN="${CMAKE_CURRENT_LIST_DIR}/tests/golden")
endif()
