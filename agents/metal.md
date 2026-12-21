# Metal

Host C++ and .metal kernels have separate language standards and build steps.
Use the [Metal inference baseline](../docs/architecture/metal-execution-runtime.md)
of macOS 26.1+, Metal 4 and Apple9 features (M3/M4). Check API availability,
GPU family and kernel-specific limits independently.

Make buffer ownership and GPU completion explicit. Keep resources alive until
submitted work finishes. metal-cpp objects need Cocoa reference-count ownership;
use NS::SharedPtr with the appropriate TransferPtr/RetainPtr semantics.

Use Metal API/shader validation and GPU captures when investigating GPU behavior.
The integration smoke kernel verifies the build/load/dispatch path only. Inference
correctness comes from an external oracle, not homegrown CPU reference kernels.
