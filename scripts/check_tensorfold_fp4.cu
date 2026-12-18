#include "mistral5_ops.cu"
#include <stdio.h>

__global__ void check(int *fail) {
  const uint8_t packed = threadIdx.x;
  const uint8_t scale = blockIdx.x;
  const __nv_bfloat162 sc = ml5_e8m0_to_bf16x2(scale);
  const float x = fp4_e2m1(packed & 15), y = fp4_e2m1(packed >> 4);
  const float* lut = ml5_fp4_table();
  const float2 wf = make_float2(lut[packed & 15], lut[packed >> 4]);
  const auto ref = __hmul2(__floats2bfloat162_rn(x, y), sc);
  const uint32_t bits = *reinterpret_cast<const uint32_t*>(&ref);
  if (bits != ml5_fp4x2_scaled_bf16(packed, sc) ||
      __float_as_uint(x) != __float_as_uint(wf.x) || __float_as_uint(y) != __float_as_uint(wf.y))
    atomicAdd(fail, 1);
}

int main() {
  int *fails;
  if (cudaMallocManaged(&fails, sizeof(int)) != cudaSuccess) return 2;
  for (int i = 0; i < 5; ++i) {
    *fails = 0;
    check<<<256,256>>>(fails);
    if (cudaDeviceSynchronize() != cudaSuccess) return 3;
    printf("FP4 mismatches %d/65536\n", *fails);
    if (*fails) return 1;
  }
  cudaFree(fails);
}
