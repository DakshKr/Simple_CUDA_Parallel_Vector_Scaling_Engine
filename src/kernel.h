#ifndef SRC_KERNEL_H_
#define SRC_KERNEL_H_

#include <cuda_runtime.h>

// Launches a simple 1D parallel matrix scaling CUDA kernel.
void LaunchVectorScaleKernel(const float* input, float* output, float scale_factor,
                            int num_elements, int block_size,
                            cudaStream_t stream = 0);

#endif  // SRC_KERNEL_H_
