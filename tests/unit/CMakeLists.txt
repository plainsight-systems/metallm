# Add unit-test executables as dependencies of this target and label their
# add_test entries "unit". CI builds this target and selects that label only.
add_custom_target(metallm_unit_tests)
