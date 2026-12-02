# Optimization log

Every step, what it changed, why, and what it measured. Machine for all numbers:
Apple M4 Pro, 14 CPU cores, 24 GB, macOS 26, OpenFHE v1.2.0 built with
`WITH_OPENMP=ON`, clang 17 (Apple), `-O3`. CKKS: ring dimension 32768,
scaling modulus 50 bits, FIXEDMANUAL scaling from step 2 on.

Workloads:

- `timeRecord`: one 512 × 512 by 512 × 512 matrix product, the first matrix
  encrypted, the second in the clear. Timer covers the product only.
- `net`: `neural_network_encrypted --samples 32 --epochs 1`, i.e. one training
  batch (encrypted forward pass, decrypt, plaintext backward pass, update) and
  one test batch of 32 images through the encrypted forward pass. Timer covers
  training and test, not key generation or data loading.

Times are medians of three runs, in seconds, from `bench.sh`. "1 thr" is
`OMP_NUM_THREADS=1`, "14 thr" all cores. `inf` is
`neural_network_encrypted --samples 256 --epochs 0` (256 test images through
the encrypted forward pass), which exists from step 6 on. All rows were
measured on 2026-12-01/02 from snapshots of the binaries of each step, back to
back, with about 10 GB of swap in use from unrelated processes. Steps 1 and 2
were measured a day earlier under 25 to 35 GB of swap and are one run each.
The step 3 single-thread training run 3 took 11066 s against 4187 and 4232
for runs 1 and 2 (the machine was busy); the median hides it.

| Step | timeRecord 1 thr | timeRecord 14 thr | net 1 thr | net 14 thr | inf 1 thr | inf 14 thr |
|---|---|---|---|---|---|---|
| 0 Original code | does not run | | does not run | | | |
| 1 Feature-major packing, OpenFHE per-term ops | not finished | | > 2 h for one layer | | | |
| 2 In-place multiply-add, FIXEDMANUAL | | | | 387 (one run) | | |
| 3 Fused multiply-accumulate | 915.7 | 120.3 | 4232 | 700 | | |
| 4 Block packing, diagonal method | 29.1 | 6.5 | 18 | 4 | | |
| 5 Depth 6, narrow output layer, hoisting | 26.7 | 6.6 | 14 | 3 | | |
| 6 Shared encodings in inference | 27.1 | 7.5 | 14.2 | 4.3 | 34.8 | 10.0 |
| 7 OpenFHE threads kept for single batches | 26.6 | 7.9 | 14.5 | 4.0 | 35.1 | 9.5 |

Thread scaling, 1 thr over 14 thr: 7.6× (timeRecord) and 6.0× (net) at
step 3, 3.4× and 3.6× at step 7. Step 3 did arithmetic over 4 MB
ciphertexts per weight and scaled with cores; the diagonal method does far
less work per byte moved and is bound by memory bandwidth. Steps 4 to 7 are
within a few percent of each other on `timeRecord`, which has no activation
and a fixed number of encodings, so steps 5 to 7 are network-only changes.

## Step 0: the code as recovered

Per-sample packing: one ciphertext per image (784 slots used of 16384). A
neuron was `EvalInnerProduct(image, weightRow)`, i.e. a ciphertext multiply
plus a rotate-and-sum, once per sample and per neuron: 32 × 512 inner products
per batch, each 10 rotations. The sources also did not compile (calls to
functions that existed in no file, mismatched ciphertext/plaintext types).
`timeRecord` generated one rotation key per slot (1023 keys at ring
dimension 32768, roughly 17 MB each) and rotated 512 × 512 × 1023 times.
No measurement possible.

## Step 1: feature-major packing

One ciphertext per input feature, one slot per sample (32 of 16384 slots
used). A layer is a weighted sum of ciphertexts with plaintext scalar
weights: no rotations, no rotation keys. Written with the OpenFHE API,
`EvalMult(ct, double)` then `EvalAddInPlace`. Both calls allocate a fresh
4 MB ciphertext per term (`EvalAddInPlace` clones its second argument for
every CKKS scaling technique except NORESCALE), so a layer is 401k large
allocations, which serialised all 14 threads on the allocator lock at about
3 cores of CPU. One hidden layer had not finished after two hours.

## Step 2: in-place multiply-add, FIXEDMANUAL scaling

Reuse one scratch ciphertext per neuron: copy-assign the input into it,
`EvalMultInPlace`, `EvalAddMutableInPlace`. With the default scaling
technique (FLEXIBLEAUTOEXT) a fresh ciphertext carries an extra modulus and
`EvalMultInPlace` rescales it first, which is an allocation and 8 NTTs per
term; FIXEDMANUAL removes that, with one explicit rescale per neuron. One
run of `net` on 14 threads: 387 s. Still allocation-bound:
`EvalMultCoreInPlace` builds a new polynomial per tower (`Times`, not an
in-place multiply).

Also fixed here: the Chebyshev coefficient convention. The generator halves
c0 for the plaintext evaluator and OpenFHE halves it again, which shifted
every encrypted ReLU by about 9.5. The program now prints the largest
encrypted-minus-plaintext logit on the first batch (1e-7 after the fix).

## Step 3: fused multiply-accumulate

`weightedSum` in `src/ckks_ops.h` walks the RNS towers and does
`y[n] += f * x[n]` with `ModMulFastConst` / `ModAddFastEq`: no allocation,
one read of the input and one read-modify-write of the accumulator per term
instead of a copy, a multiply pass and an add pass. Memory-bandwidth bound.
Commit bc8200f.

## Step 4: block packing and the diagonal method

Steps 1 to 3 use 32 of the 16384 slots of every ciphertext, so a layer is
784 × 512 ciphertext operations whatever the batch. Step 4 packs the whole
batch into one ciphertext per 512 features: slot = feature × 32 + sample.
A layer is then a matrix-vector product per chunk, done with the
Halevi-Shoup diagonal method: output block j is Σ_d rot(x, d)[j] · W[j+d][j],
one rotation and one plaintext multiply per diagonal, and with baby-step
giant-step (d = 16 g + b) only 15 + 31 distinct rotations, so 46 rotation
keys (about 0.8 GB) instead of one per diagonal. Per training batch the
hidden layer is 61 rotations, 1024 plaintext multiplies and 1024 plaintext
encodings (the weights change every step, so the diagonals are re-encoded;
for inference they would be encoded once). The hidden layer comes out
already packed, so ReLU is one `EvalChebyshevSeries` instead of 512, and the
output layer is the same kernel with a 512 × 10 matrix (only 10 of 512
output blocks non-zero; a rotate-and-sum would be cheaper here and is left
for a later step). Depth is unchanged (1 + 5 + 1). Memory per batch drops
from about 3 GB of input ciphertexts to tens of MB, which also takes the
swap pressure out of the measurement.

Trade-off: the single Chebyshev evaluation is now one serial ciphertext
operation (OpenFHE's own OpenMP over towers is all the parallelism it gets),
so it bounds the 14-thread speedup; the rotations and plaintext multiplies
parallelise over the 32 giant steps.

Profile of a single-threaded `net` run at step 4 (26 s; `sample`, main
thread, inclusive): plaintext encoding of the weight diagonals 45%,
rotations 34%, plaintext multiplies 12%, Chebyshev ReLU 2.5%, decryption and
encryption about 1%. The encoding share is 1536 `MakeCKKSPackedPlaintext`
calls per forward pass (1024 for the hidden layer, 512 for the output layer),
each a 16384-point inverse FFT, rounding, and one NTT per tower.

## Step 5: one tower fewer, a narrow output layer, hoisted baby steps

Three changes to the same kernel, measured together:

- The Chebyshev series is evaluated on [-1, 1]. OpenFHE spends a level on
  the affine map from [a, b]; folding that map into the hidden layer's weights
  and bias (and undoing it after decryption) drops the multiplicative depth
  from 7 to 6, so every ciphertext, plaintext, rotation key and NTT is one
  tower (12%) smaller.
- The output layer has 10 outputs, so the diagonal method encoded 512
  plaintexts of which each had 10 live blocks. `matVecNarrow` does one
  plaintext multiply per output and a rotate-and-sum over the 512 blocks
  (9 rotations, all with keys the baby and giant steps already need): 10
  encodings instead of 512.
- Baby-step rotations are hoisted (`EvalFastRotationPrecompute` once per
  input ciphertext, `EvalFastRotation` per step), so the key-switching digit
  decomposition is shared by the 15 rotations of a chunk.

## Step 6: share weight encodings across inference batches

After step 5 encoding the weight diagonals is 55% of a single-threaded
forward pass (1034 `MakeCKKSPackedPlaintext` calls: 1024 for the hidden
layer, 10 for the output layer). In training the weights change every batch,
so that count is fixed. In inference they do not, and `matVec` already
applies each encoded diagonal to every batch it is given, so the test pass
now hands `kPassBatches = 4` batches (128 images) to one forward call: the
encodings are amortised 4×, and the four Chebyshev evaluations run in
parallel (OpenMP over batches), which removes the serial ReLU of steps 4
and 5 from the critical path. Memory grows with the pass size (baby-step
ciphertexts for every batch), so 4 is a compromise for this machine.
`--epochs 0` runs the test pass only, for an inference measurement.

## Step 7 (rejected): fused plaintext multiply-add

Tried: replace `EvalMult(rotated, plaintext)` plus `EvalAddMutableInPlace`
in the inner loop of `matVec` (1024 allocations of 3 MB and two passes per
layer) with a hand-written `acc[n] += x[n] * p[n]` over the RNS towers using
`ModMulFast` / `ModAddFastEq`, the same Barrett arithmetic OpenFHE's vector
operators use. Measured single-threaded, same machine, back to back:
training workload 14.1 s with step 6 against 23.4 s with the fused loop,
`timeRecord` 27 s against 57 s. OpenFHE's `NativeVectorT` loops run over
contiguous arrays with the modulus and its Barrett constant hoisted and get
vectorised; the element-wise version goes through `PolyImpl::operator[]`
and a per-call `GetMSB`, and loses more than the allocation saved. The same
idea paid off in step 3 because there the alternative was a per-term
allocation of a whole ciphertext plus three passes; here the allocation
is per 16 terms. Reverted; kept here so it is not tried again.

## Step 7: keep OpenFHE's threads for a single batch

Found by the measurement: on 14 threads the training workload took 3 s at
step 5 and 4.3 s at step 6. Step 6 wrapped the per-batch bias add and
Chebyshev evaluation in `#pragma omp parallel for` over batches; with one
batch that is a one-iteration parallel region, and OpenMP disables nested
parallelism inside it, so OpenFHE's own threading of the Chebyshev
evaluation (the one serial ciphertext operation of the pass) was switched
off. `if (batches > 1)` on the pragma restores it for training while keeping
the parallel batches for inference passes. Measured: training 4.3 s to 4.0 s
on 14 threads (step 5 had 3 s, but with a `--epochs 1` timer that only
resolved whole seconds), inference 10.0 s to 9.5 s; single-thread times
unchanged within noise. Commit 2b1f95e.
