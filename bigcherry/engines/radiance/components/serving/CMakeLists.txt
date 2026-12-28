cmake_minimum_required(VERSION 3.21)
project(bc_serving_component LANGUAGES CXX)
find_package(radiance REQUIRED)
rad_plugin_defaults()

set(RADIANCE_SRC "" CACHE PATH "Radiance source tree for contract source checks")

# RFC 8785 JCS, SHA-256 and the shared strict manifest reader (RSC08 slice 2): one source list, bc_serving_v2.cmake, which
# radiance's core also builds (managed patch rad0011).
include("${CMAKE_CURRENT_SOURCE_DIR}/bc_serving_v2.cmake")

# The serving manifest v2 contract (contract/README.md): the field registry contract/serving.toml and its generator.
# GPU-free and independent of bc_serving, whose typed model it generates (generated/, committed; bc_contract_check
# fails CI when a committed file differs from the generator's output).
bc_add_contract_generator()

# The helpers' expert ownership, shared with moe-remote's r3_moe_worker (bc_experts.cmake). bc-serve's manifest writer plans owner maps with it (manifest_writer.cpp).
include("${CMAKE_CURRENT_SOURCE_DIR}/bc_experts.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/owner_map.cmake")

# One read-only worker telemetry producer also used by the v2 S13 receipt tests.
# The runtime guard consumes the same typed publisher, not a second SHM parser.
add_library(bc_serving_v2_runtime_receipt STATIC v2/runtime_receipt.cpp)
target_link_libraries(bc_serving_v2_runtime_receipt PUBLIC bc_serving_v2)
target_include_directories(bc_serving_v2_runtime_receipt PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../moe-remote" "${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/mailbox")
target_compile_features(bc_serving_v2_runtime_receipt PUBLIC cxx_std_20)

add_library(bc_feature_state STATIC feature_state.cpp)
target_compile_features(bc_feature_state PUBLIC cxx_std_20)
target_include_directories(bc_feature_state PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(bc_feature_state PUBLIC bc_json_dependency)

set(bc_manifest_writer_sources
  manifest_writer.cpp serving.cpp config_loader.cpp calibration.cpp ledger.cpp rank_demand.cpp
  live_policy.cpp live_policy_manifest.cpp plan_cache.cpp xbigcherry.cpp v2/s10_inputs.cpp v2/p1_producer.cpp)
# The YAML reader: rapidyaml, the library Radiance reads its own configuration with, taken from the pinned source tree.
# The implementation unit is a two-line file written into the build tree, so no object is built from outside it.
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/ryml_impl.cpp" "#define RYML_SINGLE_HDR_DEFINE_NOW\n#include <ryml.hpp>\n")
add_library(bc_yaml STATIC yaml_reader.cpp "${CMAKE_CURRENT_BINARY_DIR}/ryml_impl.cpp")
target_include_directories(bc_yaml PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(bc_yaml SYSTEM PRIVATE "${RADIANCE_SRC}/vendor/rapidyaml")
target_link_libraries(bc_yaml PUBLIC bc_json_dependency)
target_compile_features(bc_yaml PUBLIC cxx_std_20)

add_library(bc_serving STATIC data_files.cpp config_init.cpp ${bc_manifest_writer_sources} session.cpp power_profile_file.cpp helper_vram.cpp stored_manifest.cpp stored_manifest_cache.cpp records_migrate.cpp records_rekey.cpp recorder_capture.cpp s8_replay.cpp runtime_guards.cpp resources.cpp manifest_power.cpp power_transaction.cpp power_linux.cpp power_records.cpp power_qualification.cpp power_diagnostics.cpp live_policy_ingest.cpp live_policy_migrate.cpp calibration_watch.cpp calibration_status.cpp sdk_check.cpp lab_experiment.cpp learned_placement.cpp keep_cache.cpp keep_disk.cpp)

target_link_libraries(bc_serving PUBLIC bc_yaml bc_jcs bc_serving_v2 bc_owner_map bc_serving_v2_runtime_receipt bc_feature_state)
target_compile_features(bc_serving PUBLIC cxx_std_20)
target_include_directories(bc_serving PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(bc_serving PUBLIC radiance::abi)
target_include_directories(bc_serving PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
# The data files bc-serve reads at run time, copied into the build output (the same set as release_archive.cpp kDataFiles).
foreach(bc_data_file archs.yaml calibration.yaml helper_profile.yaml)
  configure_file("${CMAKE_CURRENT_SOURCE_DIR}/../../${bc_data_file}" "${CMAKE_CURRENT_BINARY_DIR}/data/${bc_data_file}" COPYONLY)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/data/${bc_data_file}" DESTINATION radiance_home/data)
endforeach()

# Inactive P1 native live-room publication. This option is linked into
# bc-serve but does not generate or activate a v2 serving manifest.
add_library(bc_serving_v2_p1_live STATIC v2/p1_live_room.cpp v2/error.cpp)
target_link_libraries(bc_serving_v2_p1_live PUBLIC radiance::abi bc_json_dependency)
target_compile_features(bc_serving_v2_p1_live PUBLIC cxx_std_20)
target_include_directories(bc_serving_v2_p1_live PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}")

target_link_libraries(bc_serving PUBLIC bc_serving_v2_p1_live)
add_library(bc_serving_v2_p1 STATIC v2/p1_measurement.cpp)
target_link_libraries(bc_serving_v2_p1 PUBLIC bc_serving_v2)
target_include_directories(bc_serving_v2_p1 PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/../moe-remote" "${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/mailbox")
target_compile_features(bc_serving_v2_p1 PUBLIC cxx_std_20)
# The P1 producer (v2/p1_producer.cpp) is part of bc_serving: the session owner writes its manifests in-process.
target_link_libraries(bc_serving PUBLIC bc_serving_v2_p1)

# Use the same HTTP implementation as the engine, from its pinned source.
add_library(bc_front_http STATIC "${RADIANCE_SRC}/vendor/cpp-httplib/httplib.cpp")
target_include_directories(bc_front_http SYSTEM PUBLIC "${RADIANCE_SRC}/vendor/cpp-httplib")
target_compile_features(bc_front_http PRIVATE cxx_std_20)
add_executable(bc-serve main.cpp release_runtime.cpp front.cpp)
target_link_libraries(bc-serve PRIVATE bc_front_http)
target_link_libraries(bc-serve PRIVATE bc_serving)
set_target_properties(bc-serve PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin")
install(TARGETS bc-serve RUNTIME DESTINATION radiance_home/bin)

# RSP01: standalone native release verification/installation. The binary is
# a run-side tool; only the build needs a C++ compiler and zlib headers.
# No Python, shell, Git or GPU service is linked into this executable.
find_package(ZLIB REQUIRED)
add_library(bc_release_core STATIC release_install.cpp release_archive.cpp sha256.cpp)
# bc-serve and bc-release share the same receipt/digest verifier; no second
# runtime implementation or Python/batch wrapper is involved.
target_link_libraries(bc-serve PRIVATE bc_release_core)
target_compile_features(bc_release_core PUBLIC cxx_std_20)
target_link_libraries(bc_release_core PUBLIC ZLIB::ZLIB bc_json_dependency)
target_include_directories(bc_release_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}")
add_executable(bc-release release_cli.cpp)
target_link_libraries(bc-release PRIVATE bc_release_core)
set_target_properties(bc-release PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin")
install(TARGETS bc-release RUNTIME DESTINATION radiance_home/bin)

include(CTest)
# The source fork omits the layouts used by this integration suite.
include("${CMAKE_CURRENT_SOURCE_DIR}/test_layouts.cmake")
if(BUILD_TESTING AND BC_TEST_LAYOUTS_DIR)
  add_executable(bc_release_install_test EXCLUDE_FROM_ALL release_install_test.cpp)
  target_link_libraries(bc_release_install_test PRIVATE bc_release_core)
  target_compile_definitions(bc_release_install_test PRIVATE
    BC_SERVE_EXE="$<TARGET_FILE:bc-serve>"
    BC_RELEASE_EXE="$<TARGET_FILE:bc-release>"
    BC_FAKE_ENGINE="$<TARGET_FILE:bc_fake_engine>"
    BC_SESSION_STORED_TEST="$<TARGET_FILE:bc_session_stored_test>")
  target_compile_definitions(bc_release_install_test PRIVATE
    BC_RELEASE_TEST_ROOT="${CMAKE_CURRENT_BINARY_DIR}"
    BC_RELEASE_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/release_testdata"
    BC_RELEASE_BINARY_PATH="$<TARGET_FILE:bc-release>")
  add_test(NAME bc_release_install_test COMMAND bc_release_install_test)
  # The shared header must compile at the HIP remote-MoE worker standard.
  add_executable(bc_callback_boundary_cpp17_test EXCLUDE_FROM_ALL callback_boundary_cpp17_test.cpp)
  set_target_properties(bc_callback_boundary_cpp17_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
  add_test(NAME bc_callback_boundary_cpp17_test COMMAND bc_callback_boundary_cpp17_test)
  add_executable(bc_callback_boundary_abi_test EXCLUDE_FROM_ALL callback_boundary_abi_test.cpp)
  target_link_libraries(bc_callback_boundary_abi_test PRIVATE ${CMAKE_DL_LIBS})
  target_link_options(bc_callback_boundary_abi_test PRIVATE -rdynamic)
  add_test(NAME bc_callback_boundary_abi_test COMMAND bc_callback_boundary_abi_test)
  add_executable(bc_live_policy_test EXCLUDE_FROM_ALL live_policy_test.cpp)
  target_link_libraries(bc_live_policy_test PRIVATE bc_serving)
  target_compile_definitions(bc_live_policy_test PRIVATE
    BC_LIVE_POLICY_DERIVE_GOLDEN="${CMAKE_CURRENT_SOURCE_DIR}/golden/live_policy_derive.golden"
    BC_CALIBRATION_PRODUCTION_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/tests/fixtures/calibration/production-2026-11-20.toml")
  add_test(NAME bc_live_policy_test COMMAND bc_live_policy_test)
  set(bc_calibration_fixture BC_CALIBRATION_PRODUCTION_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/tests/fixtures/calibration/production-2026-11-20.toml")
  add_executable(bc_live_policy_migrate_test EXCLUDE_FROM_ALL live_policy_migrate_test.cpp)
  target_link_libraries(bc_live_policy_migrate_test PRIVATE bc_serving)
  target_compile_definitions(bc_live_policy_migrate_test PRIVATE BC_CALIBRATION_FIXTURES="${CMAKE_CURRENT_LIST_DIR}/../../../../tools/tests/fixtures/calibration")
  add_test(NAME bc_live_policy_migrate_test COMMAND bc_live_policy_migrate_test)
  add_executable(bc_live_policy_ingest_test EXCLUDE_FROM_ALL live_policy_ingest_test.cpp)
  target_link_libraries(bc_live_policy_ingest_test PRIVATE bc_serving)
  target_compile_definitions(bc_live_policy_ingest_test PRIVATE
    ${bc_calibration_fixture}
    BC_CALIBRATION_HASH_ONLY_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/tests/fixtures/calibration/production-2026-11-19-with-hash-only.toml")
  add_test(NAME bc_live_policy_ingest_test COMMAND bc_live_policy_ingest_test)
  add_executable(bc_calibration_watch_test EXCLUDE_FROM_ALL calibration_watch_test.cpp)
  target_link_libraries(bc_calibration_watch_test PRIVATE bc_serving)
  target_compile_definitions(bc_calibration_watch_test PRIVATE
    BC_EXAMPLE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/../../../../docs/design/serving-manifest-v2/example.flashnext-4gpu.json")
  add_test(NAME bc_calibration_watch_test COMMAND bc_calibration_watch_test)
  add_executable(bc_calibration_status_test EXCLUDE_FROM_ALL calibration_status_test.cpp)
  target_link_libraries(bc_calibration_status_test PRIVATE bc_serving)
  add_test(NAME bc_calibration_status_test COMMAND bc_calibration_status_test)
  add_executable(bc_tail_budget_test EXCLUDE_FROM_ALL tail_budget_test.cpp)
  target_link_libraries(bc_tail_budget_test PRIVATE bc_serving)
  add_test(NAME bc_tail_budget_test COMMAND bc_tail_budget_test)
  add_executable(bc_helper_memory_test EXCLUDE_FROM_ALL helper_memory_test.cpp)
  target_link_libraries(bc_helper_memory_test PRIVATE bc_serving)
  add_test(NAME bc_helper_memory_test COMMAND bc_helper_memory_test)
  add_executable(bc_context_limit_test EXCLUDE_FROM_ALL context_limit_test.cpp)
  target_link_libraries(bc_context_limit_test PRIVATE bc_serving)
  add_test(NAME bc_context_limit_test COMMAND bc_context_limit_test)

  # RSC02: a card-free stand-in for the engine (/health, /v1/completions, --plan-memory), for the session owner's tests.
  add_executable(bc_fake_engine EXCLUDE_FROM_ALL session_fake_engine.cpp sha256.cpp)
  target_link_libraries(bc_fake_engine PRIVATE bc_json_dependency radiance::abi)
  target_compile_features(bc_fake_engine PRIVATE cxx_std_20)
  add_dependencies(bc_release_install_test bc-serve bc-release bc_fake_engine)
  add_executable(bc_config_init_test EXCLUDE_FROM_ALL config_init_test.cpp)
  target_link_libraries(bc_config_init_test PRIVATE bc_serving)
  target_compile_definitions(bc_config_init_test PRIVATE BC_CONFIGS_DIR="${BC_TEST_LAYOUTS_DIR}")
  add_test(NAME bc_config_init_test COMMAND bc_config_init_test)
  add_executable(bc_expert_split_test EXCLUDE_FROM_ALL expert_split_test.cpp)
  add_test(NAME bc_expert_split_test COMMAND bc_expert_split_test)
  add_executable(bc_data_files_test EXCLUDE_FROM_ALL data_files_test.cpp)
  target_link_libraries(bc_data_files_test PRIVATE bc_serving)
  add_test(NAME bc_data_files_test COMMAND bc_data_files_test)
  add_executable(bc_yaml_reader_test EXCLUDE_FROM_ALL yaml_reader_test.cpp)
  target_link_libraries(bc_yaml_reader_test PRIVATE bc_yaml)
  add_test(NAME bc_yaml_reader_test COMMAND bc_yaml_reader_test)
  add_executable(bc_helper_vram_test EXCLUDE_FROM_ALL helper_vram_test.cpp)
  target_link_libraries(bc_helper_vram_test PRIVATE bc_serving)
  add_test(NAME bc_helper_vram_test COMMAND bc_helper_vram_test)
  add_executable(bc_engine_identity_test EXCLUDE_FROM_ALL engine_identity_test.cpp)
  target_link_libraries(bc_engine_identity_test PRIVATE bc_serving)
  add_test(NAME bc_engine_identity_test COMMAND bc_engine_identity_test)
  add_executable(bc_serving_test EXCLUDE_FROM_ALL serving_test.cpp)
  target_link_libraries(bc_serving_test PRIVATE bc_serving)
  target_compile_definitions(bc_serving_test PRIVATE
    ${bc_calibration_fixture} BC_CONFIGS_DIR="${BC_TEST_LAYOUTS_DIR}")
  add_dependencies(bc_serving_test bc_fake_engine bc-serve)
  target_compile_definitions(bc_serving_test PRIVATE BC_FAKE_ENGINE="$<TARGET_FILE:bc_fake_engine>")
  target_compile_definitions(bc_serving_test PRIVATE BC_SERVE_EXE="$<TARGET_FILE:bc-serve>")
  add_test(NAME bc_serving_test COMMAND bc_serving_test)
  set_tests_properties(bc_serving_test PROPERTIES TIMEOUT 240)
  add_executable(bc_power_transaction_test EXCLUDE_FROM_ALL power_transaction_acceptance_test.cpp)
  target_link_libraries(bc_power_transaction_test PRIVATE bc_serving)
  add_test(NAME bc_power_transaction_test COMMAND bc_power_transaction_test)
  # Step 3: independently built card-free guards and real v2 power bridge.
  add_executable(bc_front_queue_test EXCLUDE_FROM_ALL front_queue_test.cpp)
  target_compile_features(bc_front_queue_test PRIVATE cxx_std_20)
  target_link_libraries(bc_front_queue_test PRIVATE bc_serving)
  add_test(NAME bc_front_queue_test COMMAND bc_front_queue_test "${BC_TEST_LAYOUTS_DIR}")
  add_executable(bc_keep_cache_test EXCLUDE_FROM_ALL keep_cache_test.cpp)
  target_link_libraries(bc_keep_cache_test PRIVATE bc_serving)
  add_test(NAME bc_keep_cache_test COMMAND bc_keep_cache_test)
  add_executable(bc_keep_disk_test EXCLUDE_FROM_ALL keep_disk_test.cpp)
  target_link_libraries(bc_keep_disk_test PRIVATE bc_serving)
  target_compile_options(bc_keep_disk_test PRIVATE -UNDEBUG)
  target_link_options(bc_keep_disk_test PRIVATE LINKER:--wrap=write LINKER:--wrap=fstatvfs)
  add_test(NAME bc_keep_disk_test COMMAND bc_keep_disk_test)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_custom_target(bc_front_http_test DEPENDS bc-serve)
  add_test(NAME bc_front_http_test COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/front_test.py" "$<TARGET_FILE:bc-serve>")
  set_tests_properties(bc_front_http_test PROPERTIES TIMEOUT 45)
  add_executable(bc_session_guards_test EXCLUDE_FROM_ALL session_guards_test.cpp)
  target_link_libraries(bc_session_guards_test PRIVATE bc_serving)
  # The declared build target runs all four heat producer contract cases by
  # default; do not register extra CTest aliases without real build targets.
  add_test(NAME bc_session_guards_test COMMAND bc_session_guards_test)
  add_executable(bc_session_stored_test EXCLUDE_FROM_ALL session_stored_test.cpp)
  target_link_libraries(bc_session_stored_test PRIVATE bc_serving)
  add_dependencies(bc_session_stored_test bc_fake_engine bc-serve)
  target_compile_definitions(bc_session_stored_test PRIVATE
    BC_FAKE_ENGINE="$<TARGET_FILE:bc_fake_engine>" BC_SERVE_EXE="$<TARGET_FILE:bc-serve>"
    BC_CONFIGS_DIR="${BC_TEST_LAYOUTS_DIR}")
  add_test(NAME bc_session_stored_test COMMAND bc_session_stored_test)
  add_dependencies(bc_release_install_test bc_session_stored_test)
  add_executable(bc_stored_manifest_cache_test EXCLUDE_FROM_ALL stored_manifest_cache_test.cpp)
  target_link_libraries(bc_stored_manifest_cache_test PRIVATE bc_serving)
  add_test(NAME bc_stored_manifest_cache_test COMMAND bc_stored_manifest_cache_test)
  add_executable(bc_records_migrate_test EXCLUDE_FROM_ALL records_migrate_test.cpp)
  target_link_libraries(bc_records_migrate_test PRIVATE bc_serving)
  target_compile_definitions(bc_records_migrate_test PRIVATE
    BC_CONTRACT_V2_DOCS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../../../docs/design/serving-manifest-v2")
  add_test(NAME bc_records_migrate_test COMMAND bc_records_migrate_test)
  add_executable(bc_stored_manifest_test EXCLUDE_FROM_ALL stored_manifest_test.cpp)
  target_link_libraries(bc_stored_manifest_test PRIVATE bc_serving)
  target_compile_definitions(bc_stored_manifest_test PRIVATE
    BC_CONTRACT_V2_DOCS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../../../docs/design/serving-manifest-v2")
  add_test(NAME bc_stored_manifest_test COMMAND bc_stored_manifest_test)
  add_executable(bc_manifest_power_test EXCLUDE_FROM_ALL manifest_power_test.cpp)
  target_link_libraries(bc_manifest_power_test PRIVATE bc_serving)
  target_compile_definitions(bc_manifest_power_test PRIVATE
    BC_CONTRACT_V2_DOCS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../../../docs/design/serving-manifest-v2")
  add_test(NAME bc_manifest_power_test COMMAND bc_manifest_power_test)
  add_executable(bc_effective_features_test EXCLUDE_FROM_ALL effective_features_test.cpp)
  target_compile_features(bc_effective_features_test PRIVATE cxx_std_20)
  target_link_libraries(bc_effective_features_test PRIVATE bc_json_dependency)
  add_test(NAME bc_effective_features_test COMMAND bc_effective_features_test)
  add_executable(bc_feature_state_test EXCLUDE_FROM_ALL feature_state_test.cpp)
  target_link_libraries(bc_feature_state_test PRIVATE bc_feature_state)
  add_test(NAME bc_feature_state_test COMMAND bc_feature_state_test)

  add_executable(bc_session_test EXCLUDE_FROM_ALL session_test.cpp)
  target_link_libraries(bc_session_test PRIVATE bc_serving)
  add_dependencies(bc_session_test bc_fake_engine bc-serve)
  target_compile_definitions(bc_session_test PRIVATE
    BC_FAKE_ENGINE="$<TARGET_FILE:bc_fake_engine>" BC_SERVE_EXE="$<TARGET_FILE:bc-serve>"
    BC_CONFIGS_DIR="${BC_TEST_LAYOUTS_DIR}")
  # The session tests run as four CTest tests of about equal run time (session_test.cpp, `--group N`), each its own
  # declared target, so CTest can run them side by side. Building any of them builds the one executable.
  foreach(bc_session_group RANGE 1 4)
    add_custom_target(bc_session_test_part${bc_session_group} DEPENDS bc_session_test)
    add_test(NAME bc_session_test_part${bc_session_group} COMMAND bc_session_test --group ${bc_session_group})
  endforeach()
  add_executable(bc_lab_trace_experiment_test EXCLUDE_FROM_ALL lab_trace_experiment_test.cpp)
  target_link_libraries(bc_lab_trace_experiment_test PRIVATE bc_json_dependency)
  set_target_properties(bc_lab_trace_experiment_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  add_test(NAME bc_lab_trace_experiment_test COMMAND bc_lab_trace_experiment_test)
  # The same executable's host-start case; a build target of the test's name so the component gate can declare it.
  add_custom_target(bc_session_host_start_test DEPENDS bc_session_test)
  add_test(NAME bc_session_host_start_test COMMAND bc_session_test --host-start-only)
  add_executable(bc_limits_test EXCLUDE_FROM_ALL limits_test.cpp)
  target_link_libraries(bc_limits_test PRIVATE bc_serving)
  add_test(NAME bc_limits_test COMMAND bc_limits_test)
  # A build target so the component test gate can declare it; building it runs the tripwire.
  add_custom_target(bc_session_callback_guard
    COMMAND ${CMAKE_COMMAND} -P "${CMAKE_CURRENT_SOURCE_DIR}/callback_boundary_guard.cmake"
    VERBATIM)
  add_test(NAME bc_session_callback_guard COMMAND ${CMAKE_COMMAND} -P "${CMAKE_CURRENT_SOURCE_DIR}/callback_boundary_guard.cmake")
  # RSC02 step 2: Python-oracle fixture comparison is compiled and exercised by the C++ component suite.
  add_executable(bc_resources_parity_test EXCLUDE_FROM_ALL resources_parity_test.cpp)
  target_link_libraries(bc_resources_parity_test PRIVATE bc_serving)
  target_compile_definitions(bc_resources_parity_test PRIVATE
    BC_RSC02_PARITY_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/golden/rsc02_resource_parity.json")
  add_test(NAME bc_resources_parity_test COMMAND bc_resources_parity_test)
  add_executable(bc_jcs_test EXCLUDE_FROM_ALL jcs_test.cpp)
  target_link_libraries(bc_jcs_test PRIVATE bc_serving)
  target_compile_definitions(bc_jcs_test PRIVATE
    BC_CONTRACT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../../../docs/design/serving-manifest-v2")
  add_test(NAME bc_jcs_test COMMAND bc_jcs_test)
  add_executable(bc_experts_test EXCLUDE_FROM_ALL experts_test.cpp)
  target_link_libraries(bc_experts_test PRIVATE bc_experts bc_jcs)
  add_test(NAME bc_experts_test COMMAND bc_experts_test "${CMAKE_CURRENT_SOURCE_DIR}/golden/owned_golden.txt")
  # Both contract tests inspect the same composed tree used by this component.
  if(NOT EXISTS "${RADIANCE_SRC}/core/config.cpp" OR NOT EXISTS "${RADIANCE_SRC}/abi/rad_builder.h")
    message(FATAL_ERROR "Contract tests require RADIANCE_SRC naming the composed Radiance source tree")
  endif()
  add_executable(bc_contract_test EXCLUDE_FROM_ALL contract/registry_test.cpp)
  target_include_directories(bc_contract_test PRIVATE "${RADIANCE_SRC}/abi")
  target_link_libraries(bc_contract_test PRIVATE bc_contract)
  target_compile_definitions(bc_contract_test PRIVATE BC_CONTRACT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    BC_CONTRACT_RADIANCE_SRC="${RADIANCE_SRC}")
  add_test(NAME bc_contract_test COMMAND bc_contract_test)
  add_executable(bc_contract_check EXCLUDE_FROM_ALL contract/contract_check.cpp)
  target_link_libraries(bc_contract_check PRIVATE bc_contract)
  target_compile_definitions(bc_contract_check PRIVATE BC_CONTRACT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    BC_CONTRACT_DOCS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../../../docs/design/serving-manifest-v2"
    BC_CONTRACT_RADIANCE_SRC="${RADIANCE_SRC}")
  add_test(NAME bc_contract_check COMMAND bc_contract_check)
  add_executable(bc_contract_identity_test EXCLUDE_FROM_ALL contract/identity_test.cpp)
  target_link_libraries(bc_contract_identity_test PRIVATE bc_contract bc_serving_v2)
  target_compile_definitions(bc_contract_identity_test PRIVATE BC_CONTRACT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  add_test(NAME bc_contract_identity_test COMMAND bc_contract_identity_test)

  # The serving manifest wire is edition 3 (the only one): its codec test and the real writer, owner planner and P1 producer
  # test link the production libraries.
  add_executable(bc_serving_v3_wire_test EXCLUDE_FROM_ALL v2/native_config_manifest_test.cpp)
  target_link_libraries(bc_serving_v3_wire_test PRIVATE bc_serving_v2)
  add_test(NAME bc_serving_v3_wire_test COMMAND bc_serving_v3_wire_test
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../docs/design/serving-manifest-v2/example.flashnext-4gpu.json")
  add_executable(bc_serving_v3_writer_test EXCLUDE_FROM_ALL manifest_writer_v3_test.cpp)
  target_link_libraries(bc_serving_v3_writer_test PRIVATE bc_serving)
  target_include_directories(bc_serving_v3_writer_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../moe-remote" "${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/mailbox")
  target_compile_definitions(bc_serving_v3_writer_test PRIVATE BC_CONFIGS_DIR="${BC_TEST_LAYOUTS_DIR}")
  add_test(NAME bc_serving_v3_writer_test COMMAND bc_serving_v3_writer_test)

  # The owner plan alone against the full manifest's, for every layout the release ships.
  add_executable(bc_owner_plan_layouts_test EXCLUDE_FROM_ALL owner_plan_layouts_test.cpp)
  target_link_libraries(bc_owner_plan_layouts_test PRIVATE bc_serving)
  target_include_directories(bc_owner_plan_layouts_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../moe-remote" "${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/mailbox")
  target_compile_definitions(bc_owner_plan_layouts_test PRIVATE BC_FAKE_ENGINE="unused" BC_SERVE_EXE="unused"
    BC_CONFIGS_DIR="${BC_TEST_LAYOUTS_DIR}")
  add_test(NAME bc_owner_plan_layouts_test COMMAND bc_owner_plan_layouts_test)

  # S9: compile and test the inactive generated v2 codec, never production linked.
  # S8: inactive typed resource and handoff rules, linked only by card-free tests.
  add_executable(bc_v2_s8_test EXCLUDE_FROM_ALL v2/s8_rules_test.cpp)
  target_link_libraries(bc_v2_s8_test PRIVATE bc_serving_v2)
  add_test(NAME bc_v2_s8_test COMMAND bc_v2_s8_test)

  # P1: native measurement publication tests.
  add_executable(bc_v2_p1_test EXCLUDE_FROM_ALL v2/p1_measurement_test.cpp)
  target_link_libraries(bc_v2_p1_test PRIVATE bc_serving_v2_p1)
  add_test(NAME bc_v2_p1_test COMMAND bc_v2_p1_test)
  add_executable(bc_v2_p1_producer_test EXCLUDE_FROM_ALL v2/p1_producer_test.cpp)
  target_link_libraries(bc_v2_p1_producer_test PRIVATE bc_serving)
  add_test(NAME bc_v2_p1_producer_test COMMAND bc_v2_p1_producer_test)
  # S13a: inactive live host/cgroup/GTT publisher, no production linkage.
  add_executable(bc_v2_p1_live_test EXCLUDE_FROM_ALL v2/p1_live_room_test.cpp)
  target_link_libraries(bc_v2_p1_live_test PRIVATE bc_serving_v2_p1_live)
  add_test(NAME bc_v2_p1_live_test COMMAND bc_v2_p1_live_test)

  # P1 native measurement: inactive card-free native publication.
  add_library(bc_serving_v2_native_measurement STATIC EXCLUDE_FROM_ALL v2/native_measurement.cpp)
  target_link_libraries(bc_serving_v2_native_measurement PUBLIC bc_serving_v2)
  target_include_directories(bc_serving_v2_native_measurement PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../moe-remote" "${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/mailbox")
  target_compile_features(bc_serving_v2_native_measurement PUBLIC cxx_std_20)
  add_executable(bc_v2_native_measurement_test EXCLUDE_FROM_ALL v2/native_measurement_test.cpp)
  target_link_libraries(bc_v2_native_measurement_test PRIVATE bc_serving_v2_native_measurement)
  add_test(NAME bc_v2_native_measurement_test COMMAND bc_v2_native_measurement_test)
  # S13b: the same typed read-only publisher is tested independently.
  # Explicit v2-only collector reads the actual worker shared-memory transport.
  # Not installed, not built by default and never linked into production.
  add_executable(bc_v2_runtime_receipt_live EXCLUDE_FROM_ALL v2/runtime_receipt_live.cpp)
  target_link_libraries(bc_v2_runtime_receipt_live PRIVATE
    bc_serving_v2_runtime_receipt bc_jcs)
  add_executable(bc_v2_runtime_receipt_test EXCLUDE_FROM_ALL v2/runtime_receipt_test.cpp)
  target_link_libraries(bc_v2_runtime_receipt_test PRIVATE bc_serving_v2_runtime_receipt)
  add_test(NAME bc_v2_runtime_receipt_test COMMAND bc_v2_runtime_receipt_test)
  add_executable(bc_v2_runtime_receipt_live_test EXCLUDE_FROM_ALL
    v2/runtime_receipt_live_test.cpp)
  target_link_libraries(bc_v2_runtime_receipt_live_test PRIVATE bc_serving_v2_runtime_receipt bc_jcs)
  add_dependencies(bc_v2_runtime_receipt_live_test bc_v2_runtime_receipt_live)
  target_compile_definitions(bc_v2_runtime_receipt_live_test PRIVATE
    BC_CONTRACT_V2_DOCS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../../../docs/design/serving-manifest-v2")
  add_test(NAME bc_v2_runtime_receipt_live_test
    COMMAND bc_v2_runtime_receipt_live_test $<TARGET_FILE:bc_v2_runtime_receipt_live>)


  add_executable(bc_s5_refusal_test EXCLUDE_FROM_ALL v2/s5_refusal_test.cpp)
  target_link_libraries(bc_s5_refusal_test PRIVATE bc_serving_v2)
  add_test(NAME bc_s5_refusal_test COMMAND bc_s5_refusal_test)
  add_executable(bc_owner_map_test EXCLUDE_FROM_ALL owner_map_test.cpp)
  target_link_libraries(bc_owner_map_test PRIVATE bc_owner_map bc_jcs)
  target_compile_definitions(bc_owner_map_test PRIVATE
    BC_CONTRACT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../../../docs/design/serving-manifest-v2")
  add_test(NAME bc_owner_map_test COMMAND bc_owner_map_test)
  # Synthetic 26 MiB model and heat records belong in the build tree, not the source checkout.
  set_tests_properties(bc_owner_map_test PROPERTIES ENVIRONMENT "TMPDIR=${CMAKE_CURRENT_BINARY_DIR}")
  add_executable(bc_learned_placement_test EXCLUDE_FROM_ALL learned_placement_test.cpp learned_placement.cpp sha256.cpp)
  target_link_libraries(bc_learned_placement_test PRIVATE bc_owner_map bc_jcs)
  add_test(NAME bc_learned_placement_test COMMAND bc_learned_placement_test)
  set_tests_properties(bc_learned_placement_test PROPERTIES ENVIRONMENT "TMPDIR=${CMAKE_CURRENT_BINARY_DIR}")
  # Radiance's plugin module defaults CMAKE_BUILD_TYPE to RelWithDebInfo, which adds -DNDEBUG and turns every assert()
  # in these tests into a no-op. Test executables keep their assertions; the assert-based tests refuse to build without.
  get_property(_bc_tests DIRECTORY PROPERTY TESTS)
  foreach(_bc_test IN LISTS _bc_tests)
    if(TARGET ${_bc_test})
      get_target_property(_bc_test_type ${_bc_test} TYPE)
      # Script guards are utility targets: nothing to compile.
      if(NOT _bc_test_type STREQUAL "UTILITY")
        target_compile_options(${_bc_test} PRIVATE -UNDEBUG)
      endif()
    endif()
  endforeach()
  # The loop above reaches only executables that are also a ctest test of the same name. A test executable run under
  # other names (bc_session_test: the part1..4 groups and the host-start check) would keep NDEBUG and silently lose every
  # assertion, so every executable named *_test keeps them, whatever its ctests are called.
  get_property(_bc_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  foreach(_bc_target IN LISTS _bc_targets)
    get_target_property(_bc_target_type ${_bc_target} TYPE)
    if(_bc_target_type STREQUAL "EXECUTABLE" AND _bc_target MATCHES "_test$")
      target_compile_options(${_bc_target} PRIVATE -UNDEBUG)
    endif()
  endforeach()
  # The tests that take their configuration from layouts/radiance. A layout change starts no engine build; the layout check
  # builds and runs these alone (tools/bigcherry/release/layout_tests.py).
  set(bc_layout_ctests bc_serving_test bc_config_init_test bc_session_stored_test bc_release_install_test
    bc_serving_v3_writer_test bc_owner_plan_layouts_test bc_session_host_start_test bc_front_queue_test
    bc_session_test_part1 bc_session_test_part2 bc_session_test_part3 bc_session_test_part4)
  set_tests_properties(${bc_layout_ctests} PROPERTIES LABELS layouts)
  add_custom_target(bc_layouts_tests DEPENDS ${bc_layout_ctests})
  # All declared component tests fail fast on a hung process in CI.
  get_property(bc_component_ctests DIRECTORY PROPERTY TESTS)
  set_tests_properties(${bc_component_ctests} PROPERTIES TIMEOUT 120)
  # The owner tests plan every case through plan_engine_only (minutes, not seconds); bc_serving_test runs the owner
  # through a full quality session per case and takes a minute and a half on a CI runner.
  set_tests_properties(bc_serving_test bc_session_test_part1 bc_session_test_part2 bc_session_test_part3 bc_session_test_part4 PROPERTIES TIMEOUT 600)
  set_tests_properties(bc_release_install_test PROPERTIES TIMEOUT 300)
  set_tests_properties(bc_session_stored_test bc_session_host_start_test bc_release_install_test PROPERTIES RESOURCE_LOCK rsc02_fake_owner)
endif()
