#!/bin/sh
# Times the encrypted work single-threaded and on all cores, three runs each, using each program's own timer
# (key generation and data loading are excluded): the matrix product, one training batch plus one test
# batch, and inference on 256 images. Usage: MNIST_DIR=... [BIN=build-dir] ./bench.sh
set -e
BIN=${BIN:-./build}  # directory of the binaries to time
run() {
    for threads in 1 "$(sysctl -n hw.ncpu 2>/dev/null || nproc)"; do
        for i in 1 2 3; do
            echo "$1 threads=$threads run=$i: $(OMP_NUM_THREADS=$threads "$@" | grep -E 'Time for encrypted|Training Time')"
        done
    done
}
run $BIN/timeRecord
run $BIN/neural_network_encrypted --samples 32 --epochs 1
run $BIN/neural_network_encrypted --samples 256 --epochs 0
