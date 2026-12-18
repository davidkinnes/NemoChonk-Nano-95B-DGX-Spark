// Check both target and draft kernel paths against independent FP4 and FP8 decoding.
#include <cstdio>
#include <cmath>
#include "mistral5_ops.cu"

constexpr int B = 67, N = 64, K = 96, E = 2;
using bf = __nv_bfloat16;

struct Fixture {
  bf x[B*K], w1_vec[B*N], w1_tc[B*N], w2_vec[B*N];
  float w2_tc[B*N], global[E], weight[B];
  alignas(16) uint8_t codes[E*N*K/2], scales[E*N*K/32];
  int ids[B], tok[B], slot[B], expert[E], start[E], count[E], tiles;
};

float dot(const Fixture& f, int b, int n) {
  constexpr float fp4[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  const int e = f.ids[b];
  float sum = 0;
  for (int k = 0; k < K; ++k) {
    const int i = (e*N + n)*K + k;
    const int q = (f.codes[i/2] >> ((i%2)*4)) & 15;
    const int s = f.scales[i/32];
    const float scale = s < 8 ? std::ldexp(float(s), -9)
                              : std::ldexp(float(8 + (s & 7)), (s >> 3) - 10);
    sum += float(f.x[b*K+k]) * fp4[q & 7] * (q & 8 ? -1 : 1) * scale * f.global[e];
  }
  return sum;
}

int main() {
  Fixture* f;
  if (cudaMallocManaged(&f, sizeof(Fixture)) != cudaSuccess) return 2;
  f->global[0] = 1.f/64;
  f->global[1] = 1.f/256;
  for (int b = 0; b < B; ++b) {
    f->ids[b] = b % 2;
    f->weight[b] = b % 3 ? .5f : .25f;
  }
  for (int i = 0; i < B*K; ++i) f->x[i] = bf(float(i % 13 - 6) / 32);
  for (int i = 0; i < E*N*K/2; ++i) f->codes[i] = uint8_t(i * 79 + i / 7);
  for (int i = 0; i < E*N*K/32; ++i) f->scales[i] = (i * 37) % 127;
  tf_ml5_moe_build_tiles<<<1,512>>>(f->ids, f->tok, f->slot, f->expert, f->start,
                                    f->count, &f->tiles, B, 1, E);
  tf_ml5_nvfp4_moe_w1_vec<<<dim3(N/4,1,B),128>>>(f->x, f->codes, f->scales,
      f->global, f->ids, f->w1_vec, B, 1, N, K, 8.f, .125f);
  tf_ml5_nvfp4_moe_w2_vec<<<dim3(N/4,B),128>>>(f->x, f->codes, f->scales,
      f->global, f->ids, f->weight, f->w2_vec, B, N, K, 1);
  tf_ml5_nvfp4_moe_w1_tc<<<dim3(1,E),512>>>(f->x, f->codes, f->scales, f->global,
      f->tok, f->slot, f->expert, f->start, f->count, &f->tiles, f->w1_tc, 1, N, K, 8.f, .125f);
  tf_ml5_nvfp4_moe_w2_tc<<<dim3(1,E),512>>>(f->x, f->codes, f->scales, f->global,
      f->tok, f->slot, f->expert, f->start, f->count, &f->tiles, f->weight, f->w2_tc, 1, N, K);
  const auto status = cudaDeviceSynchronize();
  if (status != cudaSuccess) {
    fprintf(stderr, "CUDA check failed: %s\n", cudaGetErrorString(status));
    return 3;
  }
  int errors = 0;
  for (int i = 0; i < B*N; ++i) {
    const float v = dot(*f, i/N, i%N);
    const float r = fmaxf(0, 8 * tanhf(v/8));
    const float w1 = float(bf(r*r)), w2 = v * f->weight[i/N];
    errors += float(f->w1_vec[i]) != w1;
    errors += float(f->w1_tc[i]) != w1;
    errors += float(f->w2_vec[i]) != float(bf(w2));
    errors += f->w2_tc[i] != w2;
  }
  cudaFree(f);
  printf("NVFP4 W1/W2 decode and prefill mismatches %d/%d\n", errors, 4*B*N);
  return errors != 0;
}
