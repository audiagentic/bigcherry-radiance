# moe-remote: the remote-MoE hand-off. The helper process (r3_moe_worker) computes routed experts for an engine on
# another card family, and the libr3moe plugin is the engine-side mailbox (RAD02, RCS04). Arch-neutral in its
# protocol; the cards it runs on are the card types in engines/radiance/archs.yaml (RAD23): the helper and the mailbox plugin are
# built for every one of them, so a new card type is a stanza there and not an edit here.
#
# Registered in the matched engine graph by native_build.cmake.
cmake_minimum_required(VERSION 3.21)
find_package(Threads REQUIRED)

# GPU targets: the card types of archs.yaml, unless -DR3MOE_TARGETS narrows them (a quick build for one card).
include_directories(${CMAKE_CURRENT_LIST_DIR}/../kernel-shared/mailbox ${CMAKE_CURRENT_LIST_DIR}/../kernel-shared/w4)
file(STRINGS ${CMAKE_CURRENT_LIST_DIR}/../../archs.yaml arch_lines REGEX "^  gfx[0-9a-f]+:$")
set(arch_targets "")
foreach(line ${arch_lines})
  string(REGEX MATCH "(gfx[0-9a-f]+)" _ "${line}")
  list(APPEND arch_targets ${CMAKE_MATCH_1})
endforeach()
if(NOT arch_targets)
  message(FATAL_ERROR "moe-remote: no card type under arch: in engines/radiance/archs.yaml")
endif()
set(R3MOE_TARGETS "${arch_targets}" CACHE STRING "GPU targets the remote-MoE helper and mailbox plugin are compiled for (default: every card type in archs.yaml)")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_LIST_DIR}/../../archs.yaml)

if(NOT EXISTS "${RADIANCE_SRC}/abi")
  message(FATAL_ERROR "moe-remote: -DRADIANCE_SRC must name a radiance source tree (no ${RADIANCE_SRC}/abi)")
endif()
# The SDK is the one the build names (BRVP06): no search of the system's ROCm.
if(NOT RAD_HIP_RUNTIME)
  message(FATAL_ERROR "moe-remote: -DRAD_HIP_RUNTIME=<sdk>/lib/libamdhip64.so is required (engine.toml build.rocm-paths passes it)")
endif()
get_filename_component(r3moe_sdk_lib "${RAD_HIP_RUNTIME}" DIRECTORY)
get_filename_component(r3moe_sdk "${r3moe_sdk_lib}" DIRECTORY)

# The helper process shares the native core, source, ABI and toolchain. Its GPU mailbox service owns one HIP stream per
# producer rank; engine-side publication/join are the plugin's kernels.
set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/r3_moe_worker.cpp PROPERTIES LANGUAGE HIP)
add_executable(r3_moe_worker ${CMAKE_CURRENT_LIST_DIR}/r3_moe_worker.cpp)
set_property(TARGET r3_moe_worker PROPERTY HIP_ARCHITECTURES ${R3MOE_TARGETS})
target_include_directories(r3_moe_worker PRIVATE ${CMAKE_CURRENT_LIST_DIR} ${CMAKE_CURRENT_LIST_DIR}/../../shim ${r3moe_sdk}/include ${RADIANCE_SRC}/libr4d)   # libr4d r4d_args.h, r4d_plugin.h
target_compile_definitions(r3_moe_worker PRIVATE __HIP_PLATFORM_AMD__ RAD_ARCH_HAVE_GGML=1)
# A stock Nano graph can omit the BF16 latent before it would be published.
set(nck_latent "${RADIANCE_SRC}/arch/mistrallarge5/rad_block_latent_moe.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${nck_latent}")
if(EXISTS "${nck_latent}")
  file(STRINGS "${nck_latent}" nck_helper REGEX "NCK06_LATENT_PUBLISH")
  if(nck_helper)
    target_compile_definitions(r3_moe_worker PRIVATE BC_NCK_MX=1)
  endif()
endif()
# The native IQ8R prequeue caller compiles in whenever the core carries the managed device weight-table ownership patch
# (rad0102: ctx.h declares claim_device_weight_tables). Whether a helper uses it is the manifest's
# helper_common/runtime/prequeue (auto or off); there is no separate build selection.
file(STRINGS "${RADIANCE_SRC}/core/runtime/ctx.h" _native_claim REGEX "claim_device_weight_tables")
if(_native_claim)
  target_compile_definitions(r3_moe_worker PRIVATE R3MOE_NATIVE_PREQUEUE=1)
else()
  target_compile_definitions(r3_moe_worker PRIVATE R3MOE_NATIVE_PREQUEUE=0)
endif()

target_include_directories(r3_moe_worker PRIVATE ${RADIANCE_SRC}/libquant)
# The helper reads its manifest section through the shared strict v1 reader (bc_serving_v2, the one the engine and bc-serve
# link): no second parser, no environment settings.
include("${CMAKE_CURRENT_LIST_DIR}/../serving/bc_serving_v2.cmake")
# Expert ownership and the container reader are bc_experts, the one implementation (the serving component builds and tests
# it; bc-serve's planning will use it in a later slice).
include("${CMAKE_CURRENT_LIST_DIR}/../serving/bc_experts.cmake")
target_link_libraries(r3_moe_worker PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>" radiance::abi bc_experts bc_serving_v2 ${CMAKE_DL_LIBS} ${RAD_HIP_RUNTIME} Threads::Threads)
# Whole rad_core is linked above, so bc_experts must not add it again (CMake 3.28 refuses the mix).
set_property(TARGET r3_moe_worker PROPERTY BC_WHOLE_RAD_CORE ON)
set_target_properties(r3_moe_worker PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/radiance_home/helpers ENABLE_EXPORTS ON)

# The host side of the hand-off (shared segment, admission ledger, placement, one live generation for the engine): a
# library of its own that the mailbox library links to, so a process holds one instance of it. It sits beside the worker
# because every released installer accepts helpers/*.so, and the engine would open a file under kernels/ as a plugin.
# BUILD_WITH_INSTALL_RPATH keeps the build directory out of both libraries. rad_event_* come from the engine at load.
add_library(bc_moe_host SHARED ${CMAKE_CURRENT_LIST_DIR}/moe_remote_hook.cpp)
set_target_properties(bc_moe_host PROPERTIES OUTPUT_NAME bc_moe_host CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/radiance_home/helpers
  BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "${r3moe_sdk_lib}")
target_compile_definitions(bc_moe_host PRIVATE __HIP_PLATFORM_AMD__=1 RAD_HAVE_HIP=1)
target_include_directories(bc_moe_host PRIVATE ${CMAKE_CURRENT_LIST_DIR} ${RADIANCE_SRC}/abi ${CMAKE_BINARY_DIR}/rad_include)
target_include_directories(bc_moe_host SYSTEM PRIVATE ${r3moe_sdk}/include)
target_link_libraries(bc_moe_host PRIVATE radiance::abi ${RAD_HIP_RUNTIME} Threads::Threads ${CMAKE_DL_LIBS})

# Remote-MoE mailbox: its own plugin, for both card families, so the hand-off runs beside libr3 on the XTX ranks
# and beside libr4d on an R9700 engine. Engine patch rad0002 declares the device ops and opens one generation per engine
# through the factory this plugin exports (bc_moe_remote_plugin_open, found with dlsym on the plugin's own handle), so
# schema/selftest loaders keep no dependency on the engine core and loading the library starts nothing.
rad_add_plugin(libr3moe kernels
  SOURCES     ${CMAKE_CURRENT_LIST_DIR}/moe_mailbox_plugin.cpp
  # BU01: inverse-map device kernel is isolated so edits do not rebuild the
  # substantially larger mailbox publish/merge/route-mark device-code unit.
  HIP_SOURCES ${CMAKE_CURRENT_LIST_DIR}/moe_mailbox_ops.hip
              ${CMAKE_CURRENT_LIST_DIR}/mailbox_inverse_kernel.hip
  GPU_TARGETS ${R3MOE_TARGETS}
  INCLUDES    ${CMAKE_CURRENT_LIST_DIR})
string(REPLACE ";" "," r3moe_targets_csv "${R3MOE_TARGETS}")
target_compile_definitions(libr3moe PRIVATE R3MOE_TARGETS="${r3moe_targets_csv}")
# The diagnostic recipe defines this for C++ callers. HIP needs the same
# opt-in so the mailbox registers exactly the operations the engine declares.
separate_arguments(mailbox_cxx_flags NATIVE_COMMAND "${CMAKE_CXX_FLAGS}")
if("-DBC_MOE_REMOTE_DIAG" IN_LIST mailbox_cxx_flags)
  target_compile_definitions(libr3moe PRIVATE $<$<COMPILE_LANGUAGE:HIP>:BC_MOE_REMOTE_DIAG>)
endif()
target_include_directories(libr3moe PRIVATE ${RADIANCE_SRC}/abi)
set_target_properties(libr3moe PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
target_link_libraries(libr3moe PRIVATE bc_moe_host ${CMAKE_DL_LIBS})
set_target_properties(libr3moe PROPERTIES BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "$ORIGIN/../helpers;${r3moe_sdk_lib}")
add_dependencies(libr3moe r3_moe_worker)

include(CTest)
get_property(_bc_worker_prior_tests DIRECTORY PROPERTY TESTS)
if(BUILD_TESTING)
  foreach(t lane_reload_test:r3_lane_reload_test lane_in_use_test:r3_lane_in_use_test f3_route_contract_test:r3_f3_route_contract_test f3_cancel_contract_test:r3_f3_cancel_contract_test f3_ticket_contract_test:r3_f3_ticket_contract_test f3_completion_contract_test:r3_f3_completion_contract_test moe_remote_topology_v26_test:r3_topology_v26_test moe_v26_gpu_contract_test:r3_v26_gpu_contract_test worker_topology_v26_test:r3_worker_topology_v26_test mailbox_trace_test:r3_mailbox_trace_test moe_remote_shm_test:r3_moe_shm_test moe_backend_test:r3_moe_backend_test worker_share_test:r3_worker_share_test worker_heat_test:r3_worker_heat_test worker_heat_source_test:r3_heat_source_test worker_policy_input_test:r3_policy_input_test worker_policy_live_test:r3_policy_live_test worker_policy_config_test:r3_policy_config_test worker_policy_driver_test:r3_policy_driver_test worker_policy_effect_test:r3_policy_effect_test worker_service_stats_test:r3_service_stats_test worker_policy_measure_test:r3_policy_measure_test worker_policy_calibration_test:r3_policy_calibration_test worker_policy_derive_test:r3_policy_derive_test worker_policy_probe_test:r3_policy_probe_test worker_policy_replay_test:r3_policy_replay_test worker_slot_pool_test:r3_worker_slot_pool_test worker_stop_cause_test:r3_worker_stop_cause_test lane_stall_test:r3_lane_stall_test replay_memory_test:r3_replay_memory_test replay_bootstrap_test:r3_replay_bootstrap_test moe_remote_epoch_test:r3_moe_epoch_test combine_f16_test:r3_combine_f16_test combine_pool_test:r3_combine_pool_test combine_epoch_test:r3_combine_epoch_test forced_move_test:r3_forced_move_test segment_version_test:r3_segment_version_test tp_exactly_once_test:r3_tp_exactly_once_test worker_footprint_test:r3_worker_footprint_test weight_footprint_test:r3_weight_footprint_test worker_credited_heat_source_test:r3_credited_heat_source_test worker_credited_heat_ring_test:r3_credited_heat_ring_test expert_reader_test:r3_expert_reader_test)
    string(REPLACE ":" ";" parts ${t})
    list(GET parts 0 src)
    list(GET parts 1 name)
    add_executable(${name} EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/${src}.cpp)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_LIST_DIR})
    set_target_properties(${name} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    add_test(NAME ${name} COMMAND ${name})
  endforeach()
  # Host-only lifetime and cancellation contract: no device or model needed.
  add_executable(r3_native_prequeue_contract_test EXCLUDE_FROM_ALL
    ${CMAKE_CURRENT_LIST_DIR}/native_prequeue_contract_test.cpp)
  target_include_directories(r3_native_prequeue_contract_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  set_target_properties(r3_native_prequeue_contract_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  add_test(NAME r3_native_prequeue_contract_test COMMAND r3_native_prequeue_contract_test)
  # Registry enumerates kernel rows before Engine group/helper binding.
  # Rows remain fixed while runtime eligibility is bound per generation.
  add_executable(r3_moe_mailbox_lifetime_test EXCLUDE_FROM_ALL
    ${CMAKE_CURRENT_LIST_DIR}/moe_mailbox_lifetime_test.cpp ${CMAKE_CURRENT_LIST_DIR}/moe_mailbox_plugin.cpp)
  target_include_directories(r3_moe_mailbox_lifetime_test PRIVATE ${RADIANCE_SRC}/abi)
  target_compile_definitions(r3_moe_mailbox_lifetime_test PRIVATE
    R3MOE_TARGETS="${r3moe_targets_csv}")
  set_target_properties(r3_moe_mailbox_lifetime_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  add_test(NAME r3_moe_mailbox_lifetime_test COMMAND r3_moe_mailbox_lifetime_test)
  # The bounded layer-map consumption wait (alive-but-never-consuming helper; sticky fault; teardown not blocked).
  add_executable(r3_layer_map_wait_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/layer_map_wait_test.cpp)
  target_include_directories(r3_layer_map_wait_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_link_libraries(r3_layer_map_wait_test PRIVATE Threads::Threads)
  set_target_properties(r3_layer_map_wait_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  add_test(NAME r3_layer_map_wait_test COMMAND r3_layer_map_wait_test)
  # Startup stage timing of the helper expert bootstrap: aggregation, the one-line log format, scope measurement. Host-only.
  add_executable(r3_bootstrap_timing_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/worker_bootstrap_timing_test.cpp)
  target_include_directories(r3_bootstrap_timing_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_link_libraries(r3_bootstrap_timing_test PRIVATE Threads::Threads)
  set_target_properties(r3_bootstrap_timing_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  add_test(NAME r3_bootstrap_timing_test COMMAND r3_bootstrap_timing_test)
  # The helper registration barrier with fake helpers (late valid, never registers, dies) and its deadline source.
  add_executable(r3_helper_registration_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/helper_registration_test.cpp)
  target_include_directories(r3_helper_registration_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_link_libraries(r3_helper_registration_test PRIVATE Threads::Threads)
  set_target_properties(r3_helper_registration_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  add_test(NAME r3_helper_registration_test COMMAND r3_helper_registration_test)
  # Closing a generation: refuse new borrows, cancel the borrowers' waits, wait for them, then free (real seal wait).
  add_executable(r3_hook_retire_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/hook_retire_test.cpp)
  target_include_directories(r3_hook_retire_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_link_libraries(r3_hook_retire_test PRIVATE Threads::Threads)
  set_target_properties(r3_hook_retire_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  add_test(NAME r3_hook_retire_test COMMAND r3_hook_retire_test)
  # The production close orchestration and the direct drain wait with two paused borrowers and a clean close.
  add_executable(r3_generation_close_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/generation_close_test.cpp)
  target_include_directories(r3_generation_close_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_link_libraries(r3_generation_close_test PRIVATE Threads::Threads)
  set_target_properties(r3_generation_close_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  add_test(NAME r3_generation_close_test COMMAND r3_generation_close_test)
  # The identity of the one live hook (serial handles; stale / foreign / address-reuse refused). Pure host code.
  add_executable(r3_hook_identity_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/hook_identity_test.cpp)
  target_include_directories(r3_hook_identity_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_link_libraries(r3_hook_identity_test PRIVATE Threads::Threads)
  set_target_properties(r3_hook_identity_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  add_test(NAME r3_hook_identity_test COMMAND r3_hook_identity_test)
  # Which kernels a rank's ticket and seal start: the launch table its row init handed over. Host only.
  add_executable(r3_rank_launch_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/rank_launch_test.cpp)
  target_include_directories(r3_rank_launch_test PRIVATE ${CMAKE_CURRENT_LIST_DIR} ${RADIANCE_SRC}/abi)
  set_target_properties(r3_rank_launch_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  add_test(NAME r3_rank_launch_test COMMAND r3_rank_launch_test)
  # The explicit factory bind against the real libr3moe, through the engine's own generation code (rad0002). Host-only.
  if(EXISTS "${RADIANCE_SRC}/core/place/bc_moe_remote.cpp")
    add_executable(r3_moe_factory_bind_test EXCLUDE_FROM_ALL
      ${CMAKE_CURRENT_LIST_DIR}/moe_factory_bind_test.cpp ${RADIANCE_SRC}/core/place/bc_moe_remote.cpp)
    target_include_directories(r3_moe_factory_bind_test PRIVATE ${RADIANCE_SRC}/abi)
    target_link_libraries(r3_moe_factory_bind_test PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)
    set_target_properties(r3_moe_factory_bind_test PROPERTIES ENABLE_EXPORTS ON CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    add_dependencies(r3_moe_factory_bind_test libr3moe)
    add_test(NAME r3_moe_factory_bind_test COMMAND r3_moe_factory_bind_test $<TARGET_FILE:libr3moe>)
  endif()
  # The native helper's expert form for IQR (int8 pair, rotation) against the engine's expert block, host only.
  add_executable(r3_native_helper_executor_iqr_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/native_helper_executor_iqr_test.cpp)
  target_include_directories(r3_native_helper_executor_iqr_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_link_libraries(r3_native_helper_executor_iqr_test PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>" radiance::abi bc_experts ${CMAKE_DL_LIBS} Threads::Threads)
  set_property(TARGET r3_native_helper_executor_iqr_test PROPERTY BC_WHOLE_RAD_CORE ON)
  set_target_properties(r3_native_helper_executor_iqr_test PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
  add_test(NAME r3_native_helper_executor_iqr_test COMMAND r3_native_helper_executor_iqr_test)
  # The helper's selection of the int8-pair expert rows against the real built kernel libraries (libr4d, libr3d-bc), host only.
  add_executable(r3_native_helper_iqr_select_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/native_helper_iqr_select_test.cpp)
  target_include_directories(r3_native_helper_iqr_select_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_link_libraries(r3_native_helper_iqr_select_test PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>" radiance::abi ${CMAKE_DL_LIBS} Threads::Threads)
  set_target_properties(r3_native_helper_iqr_select_test PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON ENABLE_EXPORTS ON)
  foreach(plugin libr4d libr3d-bc libr2d-bc libr2d)
    if(TARGET ${plugin})
      add_dependencies(r3_native_helper_iqr_select_test ${plugin})
    endif()
  endforeach()
  add_test(NAME r3_native_helper_iqr_select_test COMMAND r3_native_helper_iqr_select_test ${CMAKE_BINARY_DIR}/radiance_home/kernels)
  # The engine's own expert block declares IQR experts against the real kernel libraries and selects the rows the helper selects, host only.
  add_executable(r3_native_helper_iqr_declare_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/native_helper_iqr_declare_test.cpp)
  target_include_directories(r3_native_helper_iqr_declare_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_link_libraries(r3_native_helper_iqr_declare_test PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>" radiance::abi bc_experts ${CMAKE_DL_LIBS} Threads::Threads)
  set_property(TARGET r3_native_helper_iqr_declare_test PROPERTY BC_WHOLE_RAD_CORE ON)
  set_target_properties(r3_native_helper_iqr_declare_test PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON ENABLE_EXPORTS ON)
  foreach(plugin libr4d libr3d-bc libr2d-bc libr2d)
    if(TARGET ${plugin})
      add_dependencies(r3_native_helper_iqr_declare_test ${plugin})
    endif()
  endforeach()
  add_test(NAME r3_native_helper_iqr_declare_test COMMAND r3_native_helper_iqr_declare_test ${CMAKE_BINARY_DIR}/radiance_home/kernels)
  add_executable(r3_native_helper_mx_declare_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/native_helper_mx_declare_test.cpp)
  target_include_directories(r3_native_helper_mx_declare_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_link_libraries(r3_native_helper_mx_declare_test PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>" radiance::abi bc_experts ${CMAKE_DL_LIBS} Threads::Threads)
  set_property(TARGET r3_native_helper_mx_declare_test PROPERTY BC_WHOLE_RAD_CORE ON)
  set_target_properties(r3_native_helper_mx_declare_test PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON ENABLE_EXPORTS ON)
  foreach(plugin libr4d libr3moe libref)
    if(TARGET ${plugin})
      add_dependencies(r3_native_helper_mx_declare_test ${plugin})
    endif()
  endforeach()
  add_test(NAME r3_native_helper_mx_declare_test COMMAND r3_native_helper_mx_declare_test ${CMAKE_BINARY_DIR}/radiance_home/kernels)
  add_executable(r3_native_helper_w4_declare_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/native_helper_w4_declare_test.cpp)
  target_include_directories(r3_native_helper_w4_declare_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_link_libraries(r3_native_helper_w4_declare_test PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>" radiance::abi bc_experts ${CMAKE_DL_LIBS} Threads::Threads)
  set_property(TARGET r3_native_helper_w4_declare_test PROPERTY BC_WHOLE_RAD_CORE ON)
  set_target_properties(r3_native_helper_w4_declare_test PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON ENABLE_EXPORTS ON)
  foreach(plugin libr4d libr4d-bc libr3d-bc libr2d libr2d-bc)
    if(TARGET ${plugin})
      add_dependencies(r3_native_helper_w4_declare_test ${plugin})
    endif()
  endforeach()
  add_test(NAME r3_native_helper_w4_declare_test COMMAND r3_native_helper_w4_declare_test ${CMAKE_BINARY_DIR}/radiance_home/kernels)
  # The typed policy and forced-schedule settings come from the manifest's generated types (bc_serving_v2's headers).
  target_link_libraries(r3_policy_config_test PRIVATE Threads::Threads bc_serving_v2)
  target_link_libraries(r3_policy_driver_test PRIVATE Threads::Threads bc_serving_v2)
  target_link_libraries(r3_policy_calibration_test PRIVATE bc_serving_v2)
  target_link_libraries(r3_policy_derive_test PRIVATE bc_serving_v2)
  target_link_libraries(r3_policy_probe_test PRIVATE bc_serving_v2)
  target_link_libraries(r3_policy_replay_test PRIVATE bc_serving_v2)
  target_link_libraries(r3_forced_move_test PRIVATE bc_serving_v2)
  target_link_libraries(r3_worker_slot_pool_test PRIVATE bc_experts)
  add_executable(r3_helper_settings_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/helper_settings_test.cpp)
  target_link_libraries(r3_helper_settings_test PRIVATE bc_serving_v2)
  target_include_directories(r3_helper_settings_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_compile_definitions(r3_helper_settings_test PRIVATE
    BC_CONTRACT_DIR="${CMAKE_CURRENT_LIST_DIR}/../../../../docs/design/serving-manifest-v2")
  add_test(NAME r3_helper_settings_test COMMAND r3_helper_settings_test)
  # Exercise the real config ABI and both helper/engine access paths without HIP.
  add_library(r3_helper_plugin_fixture SHARED EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/helper_plugin_fixture.cpp)
  target_include_directories(r3_helper_plugin_fixture PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../../shim ${RADIANCE_SRC}/libr4d ${RADIANCE_SRC}/abi)
  target_link_options(r3_helper_plugin_fixture PRIVATE -Wl,-Bsymbolic-functions)
  target_compile_features(r3_helper_plugin_fixture PRIVATE cxx_std_17)
  # RUM32 D2-2: the helper's kernel libraries as one ordered registry set, over mock providers (one source, several builds).
  set(helper_mock_dir ${CMAKE_CURRENT_BINARY_DIR}/helper_mocks)
  set(helper_mock_targets "")
  function(helper_mock name target)
    add_library(${name} SHARED EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/helper_plugin_mock.cpp)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../../shim ${RADIANCE_SRC}/abi ${RADIANCE_SRC}/libr4d)
    target_compile_features(${name} PRIVATE cxx_std_17)
    target_compile_definitions(${name} PRIVATE MOCK_NAME="${name}" MOCK_TARGET="${target}" ${ARGN})
    set_target_properties(${name} PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${helper_mock_dir})
    set(helper_mock_targets ${helper_mock_targets} ${name} PARENT_SCOPE)
  endfunction()
  helper_mock(mock_a "gfx1100" MOCK_USES_GENERIC MOCK_LAYOUT)
  helper_mock(mock_b "gfx1100")
  helper_mock(mock_gen "gfx1100 gfx1201" MOCK_GENERIC)
  helper_mock(mock_other "gfx1201")
  helper_mock(mock_gen_other "gfx1201" MOCK_GENERIC MOCK_NO_CONFIGURE)
  helper_mock(mock_family "gfx10-3-generic")
  helper_mock(mock_badabi "gfx1100" MOCK_BADABI)
  helper_mock(mock_badlayout "gfx1100" MOCK_BADLAYOUT)
  helper_mock(mock_openfail "gfx1100" MOCK_OPEN_FAIL)
  helper_mock(mock_noconf "gfx1100" MOCK_NO_CONFIGURE)
  helper_mock(mock_reject "gfx1100" MOCK_NO_CONFIGURE MOCK_REJECT_CONFIGURE)
  add_executable(r3_helper_plugin_set_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/helper_plugin_set_test.cpp)
  target_include_directories(r3_helper_plugin_set_test PRIVATE ${CMAKE_CURRENT_LIST_DIR} ${CMAKE_CURRENT_LIST_DIR}/../../shim ${RADIANCE_SRC}/core ${RADIANCE_SRC}/abi ${RADIANCE_SRC}/libr4d)
  target_link_libraries(r3_helper_plugin_set_test PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>" radiance::abi bc_serving_v2 ${CMAKE_DL_LIBS} ${RAD_HIP_RUNTIME} Threads::Threads)
  set_target_properties(r3_helper_plugin_set_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  add_dependencies(r3_helper_plugin_set_test ${helper_mock_targets})
  add_test(NAME r3_helper_plugin_set_test COMMAND r3_helper_plugin_set_test ${helper_mock_dir})
  add_executable(r3_helper_plugin_config_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/helper_plugin_config_test.cpp)
  target_include_directories(r3_helper_plugin_config_test PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../../shim ${RADIANCE_SRC}/libr4d)
  target_link_libraries(r3_helper_plugin_config_test PRIVATE bc_serving_v2 ${CMAKE_DL_LIBS})
  add_dependencies(r3_helper_plugin_config_test r3_helper_plugin_fixture)
  add_test(NAME r3_helper_plugin_config_test COMMAND r3_helper_plugin_config_test $<TARGET_FILE:r3_helper_plugin_fixture>)
  target_link_libraries(r3_replay_bootstrap_test PRIVATE Threads::Threads)
  target_link_libraries(r3_expert_reader_test PRIVATE Threads::Threads)
  include("${CMAKE_CURRENT_LIST_DIR}/../serving/test_layouts.cmake" OPTIONAL)
  target_compile_definitions(r3_worker_slot_pool_test PRIVATE R3_CONFIGS_DIR="${BC_TEST_LAYOUTS_DIR}")
  # offline replay of the live placement policy over a recorded heat series (a tool, not a test)
  add_executable(r3_policy_replay EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/worker_policy_replay_main.cpp)
  target_include_directories(r3_policy_replay PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  set_target_properties(r3_policy_replay PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  target_link_libraries(r3_policy_replay PRIVATE bc_serving_v2)
  add_executable(r3_mailbox_completion_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/mailbox_completion_test.cpp)
  target_include_directories(r3_mailbox_completion_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_link_libraries(r3_mailbox_completion_test PRIVATE Threads::Threads)
  set_target_properties(r3_mailbox_completion_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  add_test(NAME r3_mailbox_completion_test COMMAND r3_mailbox_completion_test)
  add_executable(r3_owner_generation_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/owner_generation_test.cpp)
  target_include_directories(r3_owner_generation_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_link_libraries(r3_owner_generation_test PRIVATE Threads::Threads)
  set_target_properties(r3_owner_generation_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  add_test(NAME r3_owner_generation_test COMMAND r3_owner_generation_test)
  add_executable(r3_admission_ledger_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/admission_ledger_test.cpp)
  target_include_directories(r3_admission_ledger_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_link_libraries(r3_admission_ledger_test PRIVATE Threads::Threads)
  set_target_properties(r3_admission_ledger_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  add_test(NAME r3_admission_ledger_test COMMAND r3_admission_ledger_test)
  target_link_libraries(r3_f3_cancel_contract_test PRIVATE Threads::Threads)
  target_link_libraries(r3_f3_ticket_contract_test PRIVATE Threads::Threads)
  target_link_libraries(r3_f3_completion_contract_test PRIVATE Threads::Threads)
  target_link_libraries(r3_moe_shm_test PRIVATE Threads::Threads)
  target_link_libraries(r3_combine_pool_test PRIVATE Threads::Threads)
  target_link_libraries(r3_combine_epoch_test PRIVATE Threads::Threads)
  target_link_libraries(r3_segment_version_test PRIVATE Threads::Threads)
  add_executable(r3_native_iq8r_worker_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/native_iq8r_worker_test.cpp)
  set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/native_iq8r_worker_test.cpp PROPERTIES LANGUAGE HIP)
  set_property(TARGET r3_native_iq8r_worker_test PROPERTY HIP_ARCHITECTURES ${R3MOE_TARGETS})
  target_include_directories(r3_native_iq8r_worker_test PRIVATE ${CMAKE_CURRENT_LIST_DIR} ${RADIANCE_SRC}/libr4d)
  target_link_libraries(r3_native_iq8r_worker_test PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>" radiance::abi bc_experts bc_serving_v2 ${CMAKE_DL_LIBS} ${RAD_HIP_RUNTIME} Threads::Threads)
  set_target_properties(r3_native_iq8r_worker_test PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON ENABLE_EXPORTS ON)
  set_property(TARGET r3_native_iq8r_worker_test PROPERTY BC_WHOLE_RAD_CORE ON)
  add_test(NAME r3_native_iq8r_worker_test COMMAND r3_native_iq8r_worker_test
    ${CMAKE_BINARY_DIR}/radiance_home/kernels/libr4d.so ${CMAKE_CURRENT_BINARY_DIR}/worker-fixture)
  # RUM38: the helper's IQR GEMMs on a real expert against a host decode. Run by hand on a leased card (it takes a real
  # container); its --host form checks the decode alone.
  add_executable(r3_native_iqr_worker_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/native_iqr_worker_test.cpp)
  set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/native_iqr_worker_test.cpp PROPERTIES LANGUAGE HIP)
  set_property(TARGET r3_native_iqr_worker_test PROPERTY HIP_ARCHITECTURES ${R3MOE_TARGETS})
  target_include_directories(r3_native_iqr_worker_test PRIVATE ${CMAKE_CURRENT_LIST_DIR} ${CMAKE_CURRENT_LIST_DIR}/../../shim ${RADIANCE_SRC}/libr4d ${RADIANCE_SRC}/libquant)
  target_link_libraries(r3_native_iqr_worker_test PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,rad_core>" radiance::abi bc_experts bc_serving_v2 ${CMAKE_DL_LIBS} ${RAD_HIP_RUNTIME} Threads::Threads)
  set_target_properties(r3_native_iqr_worker_test PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON ENABLE_EXPORTS ON)
  set_property(TARGET r3_native_iqr_worker_test PROPERTY BC_WHOLE_RAD_CORE ON)
  # The fixture runs only on a leased card matching the selected provider.
  # RAD29: route compaction vs the per-route-atomic loop it replaced (equivalence; --bench for timing). Needs a GPU.
  add_executable(r3_route_compact_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/route_compact_test.hip)
  set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/route_compact_test.hip PROPERTIES LANGUAGE HIP)
  set_property(TARGET r3_route_compact_test PROPERTY HIP_ARCHITECTURES ${R3MOE_TARGETS})
  target_include_directories(r3_route_compact_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_link_libraries(r3_route_compact_test PRIVATE radiance::abi ${RAD_HIP_RUNTIME})
  set_target_properties(r3_route_compact_test PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
  add_test(NAME r3_route_compact_test COMMAND r3_route_compact_test)
  # RHP11: GPU-only HIP graph proxy for the immutable AQL kernarg pointer.
  # This target is built card-free but must only run under an explicit GPU lease.
  add_executable(r3_ticket_replay_test EXCLUDE_FROM_ALL ${CMAKE_CURRENT_LIST_DIR}/ticket_replay_test.hip)
  set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/ticket_replay_test.hip PROPERTIES LANGUAGE HIP)
  set_property(TARGET r3_ticket_replay_test PROPERTY HIP_ARCHITECTURES ${R3MOE_TARGETS})
  target_include_directories(r3_ticket_replay_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
  target_link_libraries(r3_ticket_replay_test PRIVATE ${RAD_HIP_RUNTIME})
  set_target_properties(r3_ticket_replay_test PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
  add_test(NAME r3_ticket_replay_test COMMAND r3_ticket_replay_test)
  # Both need a GPU: labelled so the card-free run (bigcherry component-tests) knows they are deliberately not declared.
  set_tests_properties(r3_route_compact_test r3_ticket_replay_test r3_native_iq8r_worker_test PROPERTIES LABELS gpu)
  # Radiance's plugin module defaults CMAKE_BUILD_TYPE to RelWithDebInfo, which adds -DNDEBUG and turns every assert()
  # in these tests into a no-op. Test executables keep their assertions; the assert-based tests refuse to build without.
  get_property(_bc_tests DIRECTORY PROPERTY TESTS)
  foreach(_bc_test IN LISTS _bc_tests)
    if(TARGET ${_bc_test} AND NOT _bc_test IN_LIST _bc_worker_prior_tests)
      target_compile_options(${_bc_test} PRIVATE -UNDEBUG)
    endif()
  endforeach()
endif()

# The native graph also registers engine tests. Mark only this component's tests
# so the bundle owner can enforce its declaration without claiming engine tests.
get_property(_bc_worker_tests DIRECTORY PROPERTY TESTS)
foreach(_test IN LISTS _bc_worker_tests)
  if(NOT _test IN_LIST _bc_worker_prior_tests)
    set_property(TEST "${_test}" APPEND PROPERTY LABELS "component-moe-remote")
  endif()
endforeach()
