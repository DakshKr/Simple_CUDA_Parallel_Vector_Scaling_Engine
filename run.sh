#!/bin/bash
set -e

make clean && make
mkdir -p artifacts

echo "[*] Running CUDA Scaling Engine Benchmarks..."
./scale_app -n 1000000 -b 256 -s 2.5 | tee artifacts/execution_log.txt
./scale_app -n 5000000 -b 512 -s 3.0 | tee -a artifacts/execution_log.txt
./scale_app -n 10000000 -b 1024 -s 4.2 | tee -a artifacts/execution_log.txt

echo "[+] Done! Log saved in artifacts/execution_log.txt"
