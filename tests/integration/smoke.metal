#include <metal_stdlib>

// A sentinel dispatch checks the toolchain, not model computation.
kernel void metallm_smoke(device uint* output [[buffer(0)]]) {
  output[0] = 0x4D45544C;
}
