# CKKS Encrypted Neural Network

A feed-forward neural network for MNIST whose forward pass runs on
homomorphically encrypted data with the CKKS scheme in
[OpenFHE](https://github.com/openfheorg/openfhe-development): the images are
encrypted on the client, both layers and the activation are evaluated on
ciphertexts, and only the layer outputs are decrypted. The code began as
Summer 2024 research at the Boston University Integrated Circuits and Systems
Group (BU RISE, mentored by Seyda Nur Guzelhan and Prof. Ajay Joshi), presented
as a poster at the BU RISE Symposium in August 2024
([docs/poster.pdf](docs/poster.pdf)). This repository is that research code
made to build, verified against a plaintext reference, and then made about
two orders of magnitude faster through a documented series of packing and
kernel optimizations ([docs/optimizations.md](docs/optimizations.md)).

## Why it is useful

- **A complete, measured example of encrypted neural-network inference on a
  CPU.** Most FHE write-ups stop at one layer or one benchmark; this one runs a
  784-512-10 network end to end on ciphertexts, checks every run against the
  plaintext network, and reports times for one thread and for all cores.
- **A reusable kernel.** `src/ckks_ops.h` contains the batch packing and an
  encrypted matrix-vector product (Halevi-Shoup diagonal method with
  baby-step giant-step and hoisted rotations) that works for any dense layer
  with up to 512 inputs per chunk and up to 512 outputs, plus a cheaper
  variant for narrow layers. It is about 150 lines on top of the stock
  OpenFHE API.
- **An optimization record.** Each step from the original design to the
  current kernel is in `docs/optimizations.md` with the reasoning, the profile
  that motivated it, and the measurement after it, which makes the repository
  a worked case study in where CKKS time actually goes (encoding, rotations,
  allocation, levels) and what to do about each.

## What is in the repository

| Path | Contents |
|---|---|
| `src/neural_network_encrypted.cpp` | The encrypted network: packing a batch, the two encrypted layers and the Chebyshev ReLU, decryption of the layer outputs, the plaintext backward pass and SGD update, the test pass, and the encrypted-versus-plaintext self-check. |
| `src/ckks_ops.h` | Packing layout, rotation-key set, `matVec` (diagonal method with baby-step giant-step), `matVecNarrow` (rotate-and-sum for few outputs), fused multiply-add. |
| `src/neural_network.cpp` | The plaintext network with the same architecture, activation approximations, loss and optimizer; trains ten networks concurrently on `std::thread`s as the original experiments did. |
| `src/Operations.*`, `src/MNISTReader.*` | Matrix helpers, Chebyshev coefficient generation, softmax and loss approximations, the backward pass, the MNIST IDX reader. Shared by both networks. |
| `src/timeRecord.cpp` | Micro-benchmark: a 512 × 512 by 512 × 512 matrix product, plaintext against encrypted, with the same kernel and parameters as the network. |
| `src/simple_matrix_multiplication.cpp` | The first experiment: interactive scalar and matrix multiplication on ciphertexts. |
| `bench.sh` | The measurement protocol: three runs each, single thread and all cores, three workloads. |
| `docs/optimizations.md` | The optimization log. |
| `docs/poster.pdf` | The 2024 poster. |

## How it works

### The network

Input 784 pixels in [0, 1], one hidden layer of 512 neurons, 10 outputs.
The activations are polynomial so that they can be evaluated under
encryption: ReLU is a degree-10 Chebyshev series on [-60, 60], softmax is
normalised `1 + x + x²/2`, the loss is cross-entropy with a Taylor log, and
the derivative of ReLU in the backward pass is a Chebyshev sigmoid. Weights
are He-initialised; mini-batch SGD with batch 32 and learning rate 0.001.
The plaintext program is the reference for all of this; the encrypted
program evaluates exactly the same functions, which is what the self-check
below verifies.

### What is encrypted

The client encrypts a batch of images under its CKKS key. The server, which
holds the weights in the clear, evaluates the hidden layer, the ReLU and the
output layer on ciphertexts and returns ciphertexts; the server never sees
pixels or activations. For inference that is the whole computation. For
training, the decrypted layer outputs feed a plaintext backward pass and
weight update on the key holder's side, as in the original research code:
training is encrypted in the forward direction and client-assisted in the
backward direction. Both programs run in one process here, with the key pair
in memory, so that the whole loop can be timed on one machine.

### CKKS parameters

Ring dimension 32768 (16384 slots), scaling modulus 50 bits, multiplicative
depth 6, FIXEDMANUAL scaling, 128-bit classical security as validated by
OpenFHE. Depth 6 is exactly the forward pass: one level for the hidden layer,
four for the degree-10 Chebyshev series on [-1, 1], one for the output
layer. The affine map from [-60, 60] to [-1, 1] that OpenFHE would spend a
level on is folded into the hidden layer's weights and bias.

### Packing

A batch of 32 images is two ciphertexts. Slot `feature × 32 + sample` holds
one pixel of one image, so 512 features fit in one ciphertext and 784 take
two. Every ciphertext is full; nothing is wasted on padding beyond the
second chunk's 240 empty feature blocks.

### The encrypted layer

A dense layer is a matrix-vector product per 512-feature chunk, computed by
the Halevi-Shoup diagonal method: output block *j* is
Σ<sub>d</sub> rot(x, d)[j] · W[(j + d) mod 512][j], one rotation and one
multiplication by a plaintext diagonal per *d*. With baby-step giant-step,
*d* = 16 g + b, the 512 rotations become 15 baby-step rotations of the input
(hoisted: the key-switching digit decomposition is shared) and 31 giant-step
rotations of partial sums, so 46 rotation keys instead of 512. The products
accumulate in place without allocating. The result is one ciphertext with
neuron *j* in block *j*, which means the ReLU is a single
`EvalChebyshevSeries` call for all 512 neurons. The 10-output layer uses
`matVecNarrow`: one plaintext multiply per output and a rotate-and-sum over
the 512 blocks with 9 rotations whose keys the baby and giant steps already
provide. Per batch the hidden layer costs 61 rotations, 1024 plaintext
multiplies and 1024 plaintext encodings of the weight diagonals; the output
layer 90 rotations and 10 multiplies.

### Inference passes

The weights do not change during inference, and `matVec` applies each
encoded diagonal to every batch it is given, so the test pass sends four
batches (128 images) through one call: the encodings are shared, and the
four Chebyshev evaluations run in parallel. `--epochs 0` runs the test pass
alone.

### Self-check

On its first forward pass the encrypted program also runs the plaintext
network on the same images and weights and prints the largest difference in
the logits. It is about 1e-7 with these parameters; a convention mismatch in
the Chebyshev coefficients found during this work had made it 9.5.

### Parallelism

CPU parallelism with OpenMP at two levels: OpenFHE is built with
`WITH_OPENMP=ON`, so a single large operation uses several cores, and the
independent ciphertext operations in `src/ckks_ops.h` (baby steps, giant
steps, outputs, batches of a pass) are `#pragma omp parallel for`.
`OMP_NUM_THREADS` controls both. This machine has no CUDA GPU and OpenFHE has
no GPU backend; all speedups here are from cores and algorithms.

## Performance

Apple M4 Pro (14 CPU cores, 24 GB), macOS 26, OpenFHE v1.2.0, clang, `-O3`.
Medians of three runs from `bench.sh`; key generation and data loading are
excluded. Three workloads:

- `timeRecord`: the 512 × 512 by 512 × 512 encrypted matrix product.
- training: `neural_network_encrypted --samples 32 --epochs 1`, one training
  batch (encrypted forward pass, decrypt, backward pass, update) and one test
  batch of 32 images.
- inference: `neural_network_encrypted --samples 256 --epochs 0`, 256 test
  images through the encrypted forward pass.

| Version | timeRecord, 1 thread | timeRecord, 14 threads | training, 1 thread | training, 14 threads | inference (256), 1 thread | inference (256), 14 threads |
|---|---|---|---|---|---|---|
| Step 3, feature-major packing, fused multiply-accumulate | 915.7 | 120.3 | 4232 | 700 | n/a | n/a |
| Step 4, block packing + diagonal method | 29.1 | 6.5 | 18 | 4 | n/a | n/a |
| Step 5, depth 6, narrow output layer, hoisting | 26.7 | 6.6 | 14 | 3 | n/a | n/a |
| Step 6, shared encodings in inference | 27.1 | 7.5 | 14.2 | 4.3 | 34.8 | 10.0 |
| Step 7, OpenFHE threads kept for single batches (current) | 26.6 | 7.9 | 14.5 | 4.0 | 35.1 | 9.5 |

From step 3 to the current code, single-threaded: 34× on the matrix product
and about 290× on the training workload. Inference runs at about 27 images/s
on 14 threads (7.3 images/s on one). The 14-thread speedup over one thread
is 3.4× to 3.7× for the current code (it was 6× to 7.6× at step 3): the
kernel is now bound by memory bandwidth, not arithmetic. The training timer
printed whole seconds through step 5; the inference workload exists from
step 6.

The code as recovered (step 0) does not compile, and its design (one
rotation-and-sum per neuron and per sample, one rotation key per slot) does
not fit in memory at these parameters; steps 1 and 2 never finished a layer
in reasonable time. The full story is in `docs/optimizations.md`.

### Results from the poster (2024)

Six configurations were timed, ten runs each: plaintext, CKKS, and CKKS with
vector-parallel execution, on an ARM machine (8 cores, 3.2 GHz) and an x86
machine (10 cores, 1.5 GHz).

| | Finding |
|---|---|
| Cost of encryption | Training on ciphertexts was roughly 6400× slower than plaintext. |
| Parallel execution | Running the networks in parallel recovered 5.67× on x86 and 2.45× on ARM. |
| Architecture | x86 outperformed ARM on the encrypted workloads once scaled for clock and cores. |

## Build

Requires CMake 3.16+, a C++17 compiler, and OpenFHE v1.2.0 built with
OpenMP. On macOS install `libomp` from Homebrew first.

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

The network programs read the four MNIST IDX files
(`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`,
`t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`) from `$MNIST_DIR`,
default `data/mnist`, which is git-ignored. `--samples N` uses the first N
training and the first N test images; `--epochs N` sets the number of epochs
(0 runs inference only). Defaults are the full data set and 15 epochs.

```bash
export MNIST_DIR=/path/to/mnist
./build/neural_network --samples 2000 --epochs 2             # plaintext reference, about 30 s
./build/neural_network_encrypted --samples 32 --epochs 1     # one encrypted training batch and test batch
./build/neural_network_encrypted --samples 256 --epochs 0    # encrypted inference on 256 images
./build/timeRecord                                           # encrypted matrix product benchmark
./build/simple_matrix_multiplication                         # interactive
./bench.sh                                                   # the performance table
```

`bench.sh` accepts `BIN=<dir>` to time a copy of the binaries, which is how
the steps in the table above were measured side by side.

## Limitations

- Training is client-assisted: the backward pass runs on decrypted
  activations, as in the original research code. Fully encrypted training
  would need bootstrapping or a much deeper parameter set.
- The activation approximations are the research design (a degree-10
  Chebyshev ReLU over [-60, 60] is coarse near zero), and the short runs used
  for timing do not train the network to a useful accuracy; the plaintext
  program reaches about 20% test accuracy after two epochs on 2000 images.
  Accuracy was not the subject of the poster or of this work.
- Weight diagonals are re-encoded for every training batch, which is about
  half of a single-threaded forward pass; the inference pass amortises them.
- The ReLU is a single serial ciphertext operation in training, so the
  all-core speedup of the training workload is bounded by it.

## Changes since the poster code

- Both network sources as recovered did not compile (calls to functions that
  existed in no file, mismatched ciphertext/plaintext types). The plaintext
  program is restored from the original CLion project and its helpers are
  shared with the encrypted one.
- The encrypted forward pass is rewritten with the block packing and the
  diagonal method described above. The original per-sample
  `EvalInnerProduct` needed a rotation-and-sum per neuron and per sample, and
  `timeRecord` generated 1023 rotation keys at ring dimension 32768.
- Chebyshev coefficients are passed to OpenFHE with c0 doubled: OpenFHE
  evaluates c0/2 + Σ c<sub>k</sub> T<sub>k</sub> and the generator had already
  halved c0.
- Weights are He-initialised. With N(0, 1) weights the hidden layer left the
  Chebyshev interval and the original run ended at NaN loss and 9.8%
  accuracy (its training_results files from August 2024); it now trains.
- MNIST paths come from `$MNIST_DIR` instead of a hard-coded home directory;
  `--samples` and `--epochs` bound a run.
- OpenMP parallelism and the measurements above.

## License

MIT, see [LICENSE](LICENSE).
