target_sources(metallm PRIVATE
    error.cpp
    files.cpp
    json.cpp
    protobuf.cpp
    sha256.cpp
    tensor.cpp)
if(METALLM_DIAGNOSTICS)
    target_sources(metallm PRIVATE alloc_diag.cpp)
endif()
