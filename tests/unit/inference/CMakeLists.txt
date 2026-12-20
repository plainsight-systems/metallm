metallm_add_unit_test(metallm_session_tests
    session_test.cpp
    scheduler_test.cpp
)

# Apply the timeout after GoogleTest has registered the individual cases.
set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/session_timeouts.cmake")
