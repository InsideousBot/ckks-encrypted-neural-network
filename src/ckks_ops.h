#ifndef CKKS_OPS_H
#define CKKS_OPS_H

#include <vector>
#include "openfhe.h"

// Block packing. One ciphertext holds a batch of kSamples samples for kBlocks features (or neurons):
// slot = block * kSamples + sample. A layer is then one matrix-vector product per chunk of kBlocks input
// features, done with the Halevi-Shoup diagonal method: output block j is sum_d rot(x, d)[j] * W[j+d][j],
// so every diagonal costs one rotation and one plaintext multiply, and with baby-step giant-step
// (d = g * kBaby + b) only kBaby + kGiant distinct rotations and rotation keys are needed.

constexpr uint32_t kSamples = 32;
constexpr uint32_t kSlots = 16384;  // ring dimension 32768 / 2
constexpr uint32_t kBlocks = kSlots / kSamples;  // 512
constexpr uint32_t kBaby = 16;
constexpr uint32_t kGiant = kBlocks / kBaby;  // 32

using DoubleMatrix = std::vector<std::vector<double>>;

inline std::vector<int32_t> rotationIndices() {
    std::vector<int32_t> indices;
    for (uint32_t b = 1; b < kBaby; ++b) indices.push_back(b * kSamples);
    for (uint32_t g = 1; g < kGiant; ++g) indices.push_back(g * kBaby * kSamples);
    return indices;
}

// samples (<= kSamples) x features -> one slot vector per chunk of kBlocks features
inline std::vector<std::vector<double>> packBlocks(const DoubleMatrix& rows) {
    size_t features = rows[0].size();
    std::vector<std::vector<double>> chunks((features + kBlocks - 1) / kBlocks, std::vector<double>(kSlots, 0.0));
    for (size_t s = 0; s < rows.size(); ++s)
        for (size_t f = 0; f < features; ++f)
            chunks[f / kBlocks][(f % kBlocks) * kSamples + s] = rows[s][f];
    return chunks;
}

// slot vector -> samples x columns (the first `columns` blocks)
inline DoubleMatrix unpackBlocks(const std::vector<double>& slots, size_t samples, size_t columns) {
    DoubleMatrix rows(samples, std::vector<double>(columns));
    for (size_t s = 0; s < samples; ++s)
        for (size_t j = 0; j < columns; ++j)
            rows[s][j] = slots[j * kSamples + s];
    return rows;
}

// One value per block, replicated over the samples of the block, encoded at `level` so it can be
// multiplied with or added to a ciphertext at that level.
inline lbcrypto::Plaintext encodeBlocks(const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& cc,
                                        const std::vector<double>& perBlock, uint32_t level) {
    std::vector<double> slots(kSlots, 0.0);
    for (size_t j = 0; j < perBlock.size() && j < kBlocks; ++j)
        for (uint32_t s = 0; s < kSamples; ++s)
            slots[j * kSamples + s] = perBlock[j];
    return cc->MakeCKKSPackedPlaintext(slots, 1, level);
}

// y = x * W for each packed batch in x (x[batch][chunk]) and a plaintext W (features x outputs,
// outputs <= kBlocks). Output block j holds output j. Consumes one level; the results are rescaled.
inline std::vector<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>> matVec(
        const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& cc,
        const std::vector<std::vector<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>>& x, const DoubleMatrix& W) {
    using namespace lbcrypto;
    const size_t batches = x.size(), chunks = x[0].size(), outputs = W[0].size();
    const uint32_t level = x[0][0]->GetLevel();

    // baby steps: rot(x, b) for every batch and chunk, hoisted: the key-switching digit decomposition of x
    // is computed once and shared by its kBaby - 1 rotations
    std::vector<Ciphertext<DCRTPoly>> baby(batches * chunks * kBaby);
#pragma omp parallel for
    for (size_t i = 0; i < batches * chunks; ++i) {
        const Ciphertext<DCRTPoly>& ct = x[i / chunks][i % chunks];
        auto digits = cc->EvalFastRotationPrecompute(ct);
        baby[i * kBaby] = ct;
        for (uint32_t b = 1; b < kBaby; ++b)
            baby[i * kBaby + b] = cc->EvalFastRotation(ct, b * kSamples, cc->GetCyclotomicOrder(), digits);
    }

    // giant steps: for each g, inner_g = sum_{c,b} rot(x_c, b) * D, then rotate inner_g by g * kBaby blocks
    std::vector<Ciphertext<DCRTPoly>> giant(batches * kGiant);
#pragma omp parallel for
    for (uint32_t g = 0; g < kGiant; ++g) {
        std::vector<Ciphertext<DCRTPoly>> inner(batches);
        for (size_t c = 0; c < chunks; ++c) {
            for (uint32_t b = 0; b < kBaby; ++b) {
                // D[j] = W[c * kBlocks + (j + b) mod kBlocks][(j - g * kBaby) mod kBlocks]
                std::vector<double> diagonal(kBlocks, 0.0);
                for (uint32_t j = 0; j < kBlocks; ++j) {
                    size_t row = c * kBlocks + (j + b) % kBlocks, col = (j + kBlocks - g * kBaby) % kBlocks;
                    if (row < W.size() && col < outputs) diagonal[j] = W[row][col];
                }
                Plaintext pt = encodeBlocks(cc, diagonal, level);
                for (size_t n = 0; n < batches; ++n) {
                    Ciphertext<DCRTPoly> product = cc->EvalMult(baby[(n * chunks + c) * kBaby + b], pt);
                    if (inner[n]) cc->EvalAddMutableInPlace(inner[n], product);
                    else inner[n] = product;
                }
            }
        }
        for (size_t n = 0; n < batches; ++n) {
            cc->RescaleInPlace(inner[n]);
            giant[n * kGiant + g] = g == 0 ? inner[n] : cc->EvalRotate(inner[n], g * kBaby * kSamples);
        }
    }

    std::vector<Ciphertext<DCRTPoly>> y(batches);
    for (size_t n = 0; n < batches; ++n) {
        y[n] = giant[n * kGiant];
        for (uint32_t g = 1; g < kGiant; ++g) cc->EvalAddMutableInPlace(y[n], giant[n * kGiant + g]);
    }
    return y;
}

// y[o] = sum_j x[block j] * W[j][o] for each output o (W is kBlocks x outputs): one plaintext multiply
// and a rotate-and-sum over the blocks per output, after which every block of y[o] holds output o. For
// few outputs this beats matVec, whose cost is kBlocks encodings and multiplies whatever the width.
// Consumes one level; the results are rescaled.
inline std::vector<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>> matVecNarrow(
        const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& cc, const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>& x,
        const DoubleMatrix& W) {
    using namespace lbcrypto;
    std::vector<Ciphertext<DCRTPoly>> y(W[0].size());
#pragma omp parallel for
    for (size_t o = 0; o < y.size(); ++o) {
        std::vector<double> column(W.size());
        for (size_t j = 0; j < W.size(); ++j) column[j] = W[j][o];
        y[o] = cc->EvalMult(x, encodeBlocks(cc, column, x->GetLevel()));
        cc->RescaleInPlace(y[o]);
        for (uint32_t k = kSamples; k < kSlots; k *= 2) {  // rotation keys: 32 * 2^i are all baby or giant steps
            Ciphertext<DCRTPoly> rotated = cc->EvalRotate(y[o], k);
            cc->EvalAddMutableInPlace(y[o], rotated);
        }
    }
    return y;
}

#endif // CKKS_OPS_H
