#include "kernel.h"
#include <cstdio>

// Custom CUDA Kernel for element-wise scaling
__global__ void VectorScaleKernel(const float* __restrict__ input,
                                  float* __restrict__ output,
                                  float scale_factor, int num_elements) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    output[idx] = input[idx] * scale_factor;
  }
}

void LaunchVectorScaleKernel(const float* input, float* output, float scale_factor,
                            int num_elements, int block_size,
                            cudaStream_t stream) {
  int grid_size = (num_elements + block_size - 1) / block_size;
  VectorScaleKernel<<<grid_size, block_size, 0, stream>>>(
      input, output, scale_factor, num_elements);
}
