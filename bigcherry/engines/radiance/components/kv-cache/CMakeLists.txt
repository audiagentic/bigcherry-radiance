# The host KV tier's cache methods (docs/design/radiance-kv-cache-methods.md): BigCherry's own sources, compiled into
# rad_core. The managed seam patch includes this file through BC_KV_CACHE_CMAKE (engine.toml repo-paths), so the engine
# and its tests build the same files.
# Replace the three cache units as a set. Refuse a changed source list before linking two owners.
get_target_property(_bc_core_sources rad_core SOURCES)
foreach(_unit IN ITEMS prefix kvtier prefix_file)
  set(_upstream "${CMAKE_CURRENT_SOURCE_DIR}/mem/${_unit}.cpp")
  if(NOT _upstream IN_LIST _bc_core_sources)
    message(FATAL_ERROR "Missing Radiance cache source ${_upstream}")
  endif()
  list(REMOVE_ITEM _bc_core_sources "${_upstream}")
  list(APPEND _bc_core_sources "${CMAKE_CURRENT_LIST_DIR}/engine/${_unit}.cpp")
endforeach()
set_property(TARGET rad_core PROPERTY SOURCES "${_bc_core_sources}")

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
  add_executable(bc_kv_cache_replay "${CMAKE_CURRENT_LIST_DIR}/tests/replay.cpp")
  target_link_libraries(bc_kv_cache_replay PRIVATE rad_core)
  add_executable(bc_kv_cache_replay_test "${CMAKE_CURRENT_LIST_DIR}/tests/trace_replay_test.cpp"
      "${CMAKE_CURRENT_LIST_DIR}/trace_record.cpp")
  target_link_libraries(bc_kv_cache_replay_test PRIVATE rad_core)
  add_test(NAME bc_kv_cache_replay_test COMMAND bc_kv_cache_replay_test)
  add_executable(bc_kv_cache_cost_bench "${CMAKE_CURRENT_LIST_DIR}/tests/cost_bench.cpp")
  target_link_libraries(bc_kv_cache_cost_bench PRIVATE rad_core)
  add_executable(bc_kv_cache_contract_test "${CMAKE_CURRENT_LIST_DIR}/tests/contract_test.cpp")
  target_link_libraries(bc_kv_cache_contract_test PRIVATE rad_core)
  add_executable(bc_kv_cache_trace_test "${CMAKE_CURRENT_LIST_DIR}/tests/trace_test.cpp")
  target_link_libraries(bc_kv_cache_trace_test PRIVATE rad_core)
  target_compile_definitions(bc_kv_cache_trace_test PRIVATE
      BC_KV_CACHE_GOLDEN="${CMAKE_CURRENT_LIST_DIR}/tests/golden")
endif()
