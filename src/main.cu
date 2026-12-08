#include <getopt.h>
#include <iostream>
#include <vector>
#include <chrono>
#include "kernel.h"

void PrintHelp(const char* prog_name) {
  std::cout << "Usage: " << prog_name << " [options]\n"
            << "Options:\n"
            << "  -n, --size <int>       Array length (default: 1048576)\n"
            << "  -b, --block <int>      Threads per block (default: 256)\n"
            << "  -s, --scale <float>    Scale factor (default: 2.5)\n"
            << "  -h, --help             Show help message\n";
}

int main(int argc, char** argv) {
  int num_elements = 1048576;  // 1M elements (~4MB)
  int block_size = 256;
  float scale_factor = 2.5f;

  static struct option long_options[] = {
      {"size", required_argument, 0, 'n'},
      {"block", required_argument, 0, 'b'},
      {"scale", required_argument, 0, 's'},
      {"help", no_argument, 0, 'h'},
      {0, 0, 0, 0}};

  int opt;
  while ((opt = getopt_long(argc, argv, "n:b:s:h", long_options, nullptr)) != -1) {
    switch (opt) {
      case 'n': num_elements = std::atoi(optarg); break;
      case 'b': block_size = std::atoi(optarg); break;
      case 's': scale_factor = static_cast<float>(std::atof(optarg)); break;
      case 'h':
      default:
        PrintHelp(argv[0]);
        return 0;
    }
  }

  std::cout << "========================================\n"
            << "     CUDA Parallel Vector Scaling       \n"
            << "========================================\n"
            << "Array Size     : " << num_elements << " elements\n"
            << "Block Size     : " << block_size << " threads\n"
            << "Scale Factor   : " << scale_factor << "\n";

  size_t bytes = num_elements * sizeof(float);

  // Allocate host vectors
  std::vector<float> h_input(num_elements, 1.0f);
  std::vector<float> h_output(num_elements, 0.0f);

  // Allocate device memory
  float *d_input = nullptr, *d_output = nullptr;
  cudaMalloc(&d_input, bytes);
  cudaMalloc(&d_output, bytes);

  // Copy data Host -> Device
  cudaMemcpy(d_input, h_input.data(), bytes, cudaMemcpyHostToDevice);

  // Benchmark timing using CUDA Events
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  LaunchVectorScaleKernel(d_input, d_output, scale_factor, num_elements, block_size);
  cudaEventRecord(stop);

  cudaMemcpy(h_output.data(), d_output, bytes, cudaMemcpyDeviceToHost);
  cudaEventSynchronize(stop);

  float ms = 0;
  cudaEventElapsedTime(&ms, start, stop);

  // Output verification check
  bool success = true;
  for (int i = 0; i < 5; ++i) {
    if (h_output[i] != 1.0f * scale_factor) {
      success = false;
      break;
    }
  }

  std::cout << "Kernel Time    : " << ms << " ms\n"
            << "Verification   : " << (success ? "PASSED" : "FAILED") << "\n"
            << "========================================\n";

  // Cleanup
  cudaFree(d_input);
  cudaFree(d_output);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  return 0;
}
