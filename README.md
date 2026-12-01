# CKKS Encrypted Neural Network

Training and inference of a feed-forward neural network on MNIST where the
data stays encrypted, using the CKKS homomorphic encryption scheme in
[OpenFHE](https://github.com/openfheorg/openfhe-development). Summer 2024
research at the Boston University Integrated Circuits and Systems Group
(BU RISE), mentored by Seyda Nur Guzelhan and Prof. Ajay Joshi. Presented as
a poster at the BU RISE Symposium, August 2024: [docs/poster.pdf](docs/poster.pdf).

## What is here

| File | What it does |
|---|---|
| `src/neural_network.cpp` | Plaintext baseline: 784-512-10 network, Chebyshev ReLU, polynomial softmax, cross-entropy, mini-batch SGD. Trains 10 independent networks on `std::thread`s and writes per-epoch loss and accuracy to `training_results_N.txt`. |
| `src/neural_network_encrypted.cpp` | The same network with the forward pass on CKKS ciphertexts: both layers and the degree-10 Chebyshev ReLU (`EvalChebyshevSeries`) run on encrypted activations. Only the layer outputs are decrypted, for the loss and the backward pass. |
| `src/ckks_ops.h` | The packing and the encrypted matrix-vector kernels (diagonal method with baby-step giant-step, rotate-and-sum) shared by the network and the benchmark. |
| `src/timeRecord.cpp` | Micro-benchmark: a 512 × 512 dot product in plaintext versus on ciphertexts, same crypto parameters as the network. |
| `src/simple_matrix_multiplication.cpp` | First experiment: interactive scalar and matrix multiplication on CKKS ciphertexts. |
| `src/Operations.*`, `src/MNISTReader.*` | Matrix helpers, Chebyshev coefficients, loss, backward pass, MNIST IDX reader, shared by the programs above. |
| `bench.sh` | The measurement below: single thread versus all cores, three runs each. |
| `docs/optimizations.md` | Log of every optimization step with its design, reasoning and measurements. |

CKKS parameters: ring dimension 32768, scaling modulus 50 bits, multiplicative
depth 6 (one matrix-vector product, the degree-10 Chebyshev series on [-1, 1],
one matrix-vector product), FIXEDMANUAL scaling.

Packing: a batch of 32 images is two ciphertexts, slot = feature × 32 + sample.
A layer is a matrix-vector product per 512-feature chunk by the Halevi-Shoup
diagonal method with baby-step giant-step (46 rotation keys), the hidden layer
comes out as one ciphertext with neuron j in block j, so the ReLU is a single
Chebyshev evaluation, and the 10 logits are a plaintext multiply and a
rotate-and-sum each. `docs/optimizations.md` has the steps that led here.

## Results (from the poster)

Six configurations were timed, ten runs each: plaintext, CKKS, and CKKS with
vector-parallel execution, on an ARM machine (8 cores, 3.2 GHz) and an x86
machine (10 cores, 1.5 GHz).

| | Finding |
|---|---|
| Cost of encryption | Training on ciphertexts was roughly 6400× slower than plaintext. |
| Parallel execution | Running the networks in parallel recovered 5.67× on x86 and 2.45× on ARM. |
| Architecture | x86 outperformed ARM on the encrypted workloads once scaled for clock and cores. |

## Performance (November 2025)

Measured on an Apple M4 Pro (14 CPU cores, 24 GB). This machine has no CUDA
GPU and OpenFHE has no GPU backend, so the parallel speedup is from CPU cores
with OpenMP, at two levels: OpenFHE itself is built with `WITH_OPENMP=ON`, and
the independent ciphertext operations in `src/ckks_ops.h` (baby steps, giant
steps, outputs) are `#pragma omp parallel for`. `OMP_NUM_THREADS` controls
both. Medians of three runs from `bench.sh`; key generation and data loading
are excluded. The algorithmic steps from the recovered code to this version
(about 100× on a single thread) are in `docs/optimizations.md`.

| Program | 1 thread | 14 threads | Speedup |
|---|---|---|---|
| `timeRecord`, 512 × 512 encrypted dot product | TBD | TBD | TBD |
| `neural_network_encrypted --samples 32 --epochs 1` (one training batch and one test batch) | TBD | TBD | TBD |

## Build

Needs OpenFHE v1.2.0 built with OpenMP. On macOS `brew install libomp` first.

```bash
git clone --branch v1.2.0 https://github.com/openfheorg/openfhe-development.git
cmake -S openfhe-development -B openfhe-development/build -DWITH_OPENMP=ON \
      -DBUILD_EXAMPLES=OFF -DBUILD_UNITTESTS=OFF -DBUILD_BENCHMARKS=OFF \
      -DCMAKE_INSTALL_PREFIX=$HOME/openfhe-install
cmake --build openfhe-development/build -j && cmake --install openfhe-development/build

cmake -B build -DCMAKE_PREFIX_PATH=$HOME/openfhe-install
cmake --build build -j
```

## Run

The two network programs read the four MNIST IDX files from `$MNIST_DIR`
(default `data/mnist`, which is git-ignored): `train-images-idx3-ubyte`,
`train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`.
`--samples N` uses the first N train and N test images, `--epochs N` the number
of epochs (defaults: all 60000, 15 epochs).

```bash
export MNIST_DIR=/path/to/mnist
./build/neural_network --samples 2000 --epochs 2       # plaintext, about 30 s
./build/neural_network_encrypted --samples 32 --epochs 1   # encrypted, see the table above
./build/timeRecord
./build/simple_matrix_multiplication                     # interactive
./bench.sh                                                # the table above
```

The encrypted program prints the largest difference between the encrypted
and a plaintext forward pass on the first batch, so the CKKS error is visible
in every run.

## Changes since the poster code

- Both network sources as recovered did not compile (calls to plaintext
  functions that were never in the file, mismatched ciphertext/plaintext
  types). The plaintext program is restored from the original CLion project
  and its helpers are shared with the encrypted one.
- The encrypted forward pass is rewritten with the block packing and the
  diagonal method (above). The old per-sample `EvalInnerProduct` needed a
  rotation-and-sum per neuron and per sample; `timeRecord` generated 1023
  rotation keys at ring dimension 32768, which does not fit in memory.
- The Chebyshev coefficients are passed to OpenFHE with c0 doubled: OpenFHE
  evaluates c0/2 + Σ c_k T_k and the generator had already halved c0, which
  shifted every encrypted ReLU by about 9.5.
- Weights are He-initialised. With N(0, 1) weights the hidden layer left the
  Chebyshev interval [-60, 60] and the original run ended at NaN loss and
  9.8 % accuracy (the training_results files from August 2024); it now trains.
- MNIST paths come from `$MNIST_DIR` instead of a hard-coded home directory;
  `--samples` and `--epochs` bound a run.
- OpenMP parallelism as measured above.
