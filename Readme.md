# Simple CUDA Parallel Vector Scaling Engine

A lightweight, high-performance CUDA project demonstrating parallel 1D array operations, CLI parsing, and CUDA timing events.

## Features
- **1D Thread Grid Decomposition**: Custom grid sizing ensuring warp alignment.
- **Dynamic CLI**: Parses array size, thread block size, and scale factors.
- **Google C++ Style Guide Compliant**: Formatted for maintainability and clarity.

## Building & Running

```bash
make
./scale_app --size 10000000 --block 512 --scale 3.5
