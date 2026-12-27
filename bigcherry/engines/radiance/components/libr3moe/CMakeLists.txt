# libr3moe: the engine side of the remote-MoE mailbox, one library per engine card from one source (KSR08). Included by
# moe-remote/CMakeLists.txt after bc_moe_host, the host side both libraries link to; it uses that file's SDK variables.
# Engine patch rad0002 declares the device ops and opens one generation per engine through the factory the host library
# exports (bc_moe_remote_plugin_open, found with dlsym on a mailbox library's handle, which also searches what it links).
# Loading a library starts nothing.
separate_arguments(mailbox_cxx_flags NATIVE_COMMAND "${CMAKE_CXX_FLAGS}")
function(bc_add_mailbox_library name card)
  rad_add_plugin(${name} kernels
    SOURCES     ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/moe_mailbox_plugin.cpp
    # BU01: the inverse-map device kernel is its own unit, so an edit there does not rebuild the much larger
    # publish/merge/route-mark unit.
    HIP_SOURCES ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/moe_mailbox_ops.hip
                ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/mailbox_inverse_kernel.hip
    GPU_TARGETS ${card}
    INCLUDES    ${CMAKE_CURRENT_FUNCTION_LIST_DIR} ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../kernel-shared/mailbox
                ${RADIANCE_SRC}/abi)
  target_compile_definitions(${name} PRIVATE BC_MAILBOX_NAME="${name}" BC_MAILBOX_CARD="${card}")
  # The diagnostic recipe defines this for C++ callers. HIP needs the same opt-in so the mailbox registers exactly the
  # operations the engine declares.
  if("-DBC_MOE_REMOTE_DIAG" IN_LIST mailbox_cxx_flags)
    target_compile_definitions(${name} PRIVATE $<$<COMPILE_LANGUAGE:HIP>:BC_MOE_REMOTE_DIAG>)
  endif()
  set_target_properties(${name} PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
    BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "$ORIGIN/../helpers;${r3moe_sdk_lib}")
  target_link_libraries(${name} PRIVATE bc_moe_host ${CMAKE_DL_LIBS})
endfunction()
bc_add_mailbox_library(libr3moe gfx1201)
bc_add_mailbox_library(libr3moe_gfx11 gfx1100)

if(BUILD_TESTING)
  # Registry enumerates kernel rows before Engine group/helper binding. Rows remain fixed while runtime eligibility is
  # bound per generation.
  add_executable(r3_moe_mailbox_lifetime_test EXCLUDE_FROM_ALL
    ${CMAKE_CURRENT_LIST_DIR}/moe_mailbox_lifetime_test.cpp ${CMAKE_CURRENT_LIST_DIR}/moe_mailbox_plugin.cpp)
  target_include_directories(r3_moe_mailbox_lifetime_test PRIVATE ${RADIANCE_SRC}/abi)
  target_compile_definitions(r3_moe_mailbox_lifetime_test PRIVATE BC_MAILBOX_NAME="libr3moe" BC_MAILBOX_CARD="gfx1201")
  set_target_properties(r3_moe_mailbox_lifetime_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
  add_test(NAME r3_moe_mailbox_lifetime_test COMMAND r3_moe_mailbox_lifetime_test)
  set_tests_properties(r3_moe_mailbox_lifetime_test PROPERTIES LABELS component-libr3moe)
  # The explicit factory bind against both real libraries, through the engine's own generation code (rad0002). Host-only.
  if(EXISTS "${RADIANCE_SRC}/core/place/bc_moe_remote.cpp")
    add_executable(r3_moe_factory_bind_test EXCLUDE_FROM_ALL
      ${CMAKE_CURRENT_LIST_DIR}/moe_factory_bind_test.cpp ${RADIANCE_SRC}/core/place/bc_moe_remote.cpp)
    target_include_directories(r3_moe_factory_bind_test PRIVATE ${RADIANCE_SRC}/abi
      ${CMAKE_CURRENT_LIST_DIR}/../kernel-shared/mailbox)
    target_link_libraries(r3_moe_factory_bind_test PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)
    set_target_properties(r3_moe_factory_bind_test PROPERTIES ENABLE_EXPORTS ON CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    add_dependencies(r3_moe_factory_bind_test libr3moe libr3moe_gfx11)
    add_test(NAME r3_moe_factory_bind_test
      COMMAND r3_moe_factory_bind_test $<TARGET_FILE:libr3moe> $<TARGET_FILE:libr3moe_gfx11>)
    set_tests_properties(r3_moe_factory_bind_test PROPERTIES LABELS component-libr3moe)
  endif()
endif()
