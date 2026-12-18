// Run on an idle GB10. Compare the full causal ranking with a CPU stable sort.
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <vector>
#include "mistral5_ops.cu"

#define CHECK(call) do { cudaError_t err = (call); if (err != cudaSuccess) { \
  fprintf(stderr, "%s at %d\n", cudaGetErrorString(err), __LINE__); return 1; } } while (0)

int main() {
  constexpr int n = 16387, rows = 7, offset = 1;
  int *pos, *slots, *result;
  unsigned *scores;
  __nv_bfloat16 *query, *key, *weights;
  CHECK(cudaMallocManaged(&pos, rows * 4));
  CHECK(cudaMallocManaged(&slots, rows * 4));
  CHECK(cudaMallocManaged(&result, rows * 2048 * 4));
  CHECK(cudaMallocManaged(&scores, rows * n * 4));
  CHECK(cudaMallocManaged(&query, rows * 512 * 2));
  CHECK(cudaMallocManaged(&key, 2 * n * 128 * 2));
  CHECK(cudaMallocManaged(&weights, rows * 4 * 2));
  const int lengths[rows] = {0, 3, 2048, 2049, 3000, 8193, n};
  for (int b = 0; b < rows; ++b) {
    pos[b] = lengths[b] - 1;
    slots[b] = b % 2;
    for (int h = 0; h < 4; ++h) {
      weights[b * 4 + h] = float(b == 4 ? 0 : h - 2);
      for (int d = 0; d < 128; ++d)
        query[b * 512 + h * 128 + d] = float((d * (b + h) + h) % 7 - 3);
    }
  }
  unsigned seed = 7;
  for (int i = 0; i < 2 * n * 128; ++i) {
    seed = seed * 1664525u + 1013904223u;
    key[i] = float(int(seed >> 28) - 8);
  }
  tf_ml5_index_scores<<<dim3(32, rows - offset), 256>>>(query, key, weights, slots, pos, scores, n, offset);
  tf_ml5_index_select<<<rows - offset, 256>>>(scores, pos, result, n, offset);
  CHECK(cudaDeviceSynchronize());
  for (int b = offset; b < rows; ++b) {
    std::vector<int> order(lengths[b]), value(lengths[b]);
    std::iota(order.begin(), order.end(), 0);
    for (int i : order) {
      for (int h = 0; h < 4; ++h) {
        int dot = 0;
        for (int d = 0; d < 128; ++d)
          dot += int(float(query[b * 512 + h * 128 + d])) * int(float(key[(slots[b] * n + i) * 128 + d]));
        value[i] += int(float(weights[b * 4 + h])) * std::max(0, dot);
      }
    }
    std::stable_sort(order.begin(), order.end(), [&](int a, int c) { return value[a] > value[c]; });
    order.resize(std::min(2048, lengths[b]));
    std::sort(order.begin(), order.end());
    if (!std::equal(order.begin(), order.end(), result + b * 2048)) {
      fprintf(stderr, "Wrong selection at length %d\n", lengths[b]);
      return 2;
    }
  }
  puts("All six causal selections matched CPU ranking.");
}
