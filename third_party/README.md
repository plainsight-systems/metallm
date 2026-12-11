# Third-party dependencies

CMake downloads Apple's metal-cpp release metal-cpp_macOS26_iOS26, commit
f567ed836e4cbb85788c42115a2682bbe68097ee, into build/<preset>/_deps/.
The archive SHA-256 is pinned in cmake/Dependencies.cmake. The upstream
Apache-2.0 license remains at metal_cpp_source-src/LICENSE.txt.

When BUILD_TESTING is on, CMake also downloads GoogleTest v1.18.0, commit
063de7e9578f82b369302001269680b4b1553359, for unit tests only; it is never
linked into the library or applications. Its archive SHA-256 is pinned in
cmake/Dependencies.cmake and its BSD-3-Clause license remains at
googletest-src/LICENSE.

The library links the system Foundation, Metal and Core ML frameworks from the
macOS SDK.

See NOTICE for attribution. Do not copy unrelated third-party trees into the
repository. Add dependencies as needed, pin sources, and preserve their notices.
