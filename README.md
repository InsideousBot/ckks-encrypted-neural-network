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
| `src/neural_network.cpp` | Plaintext baseline: 784-512-10 network, ReLU and softmax, cross-entropy, mini-batch SGD. Trains 10 independent networks on `std::thread`s and writes per-epoch loss and accuracy to a results file. |
| `src/neural_network_encrypted.cpp` | The same network with inputs and activations as CKKS ciphertexts. ReLU, sigmoid and log are replaced by degree-10 Chebyshev series evaluated with `EvalChebyshevSeries`; softmax and the loss are approximated the same way. |
| `src/timeRecord.cpp` | Micro-benchmark: a 512 × 512 dot product in plaintext versus on ciphertexts, same crypto parameters as the network. |
| `src/simple_matrix_multiplication.cpp` | First experiment: interactive scalar and matrix multiplication on CKKS ciphertexts. |

CKKS parameters: ring dimension 32768, scaling modulus 50 bits, multiplicative
depth sized for one hidden layer plus the Chebyshev evaluations.

## Results (from the poster)

Six configurations were timed, ten runs each: plaintext, CKKS, and CKKS with
vector-parallel execution, on an ARM machine (8 cores, 3.2 GHz) and an x86
machine (10 cores, 1.5 GHz).

| | Finding |
|---|---|
| Cost of encryption | Training on ciphertexts was roughly 6400× slower than plaintext. |
| Parallel execution | Running the networks in parallel recovered 5.67× on x86 and 2.45× on ARM. |
| Architecture | x86 outperformed ARM on the encrypted workloads once scaled for clock and cores. |

## Build

These are OpenFHE example programs. OpenFHE's CMake builds every `.cpp` in
`src/pke/examples`, so:

```bash
git clone --branch v1.2.0 https://github.com/openfheorg/openfhe-development.git
cp src/*.cpp openfhe-development/src/pke/examples/
cd openfhe-development && mkdir build && cd build
cmake -DBUILD_EXAMPLES=ON .. && make -j
./bin/examples/pke/neural_network_encrypted
```

The MNIST file paths at the top of `main()` in the two network programs are
hard-coded to the machine the experiments ran on. Point them at the four
IDX files from [yann.lecun.com/exdb/mnist](http://yann.lecun.com/exdb/mnist/)
before building.

## Status

Research code, as run for the poster, with the file paths and the original
C++17 as they were. Not maintained.
