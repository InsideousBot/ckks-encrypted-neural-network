#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include "openfhe.h"
#include "ckks_ops.h"
#include "Operations.h"

using namespace std;
using namespace chrono;
using namespace lbcrypto;

// Encrypted dot product: mat1 packed kSamples rows per ciphertext (see ckks_ops.h), one baby-step
// giant-step matrix-vector product per ciphertext against the plaintext mat2.
vector<Ciphertext<DCRTPoly>> encryptRows(const KeyPair<DCRTPoly>& keys, const DoubleMatrix& matrix,
                                         const CryptoContext<DCRTPoly>& cc) {
    vector<Ciphertext<DCRTPoly>> encRows(matrix.size() / kSamples);
#pragma omp parallel for
    for (size_t n = 0; n < encRows.size(); ++n) {
        DoubleMatrix rows(matrix.begin() + n * kSamples, matrix.begin() + (n + 1) * kSamples);
        encRows[n] = cc->Encrypt(keys.publicKey, cc->MakeCKKSPackedPlaintext(packBlocks(rows)[0]));
    }
    return encRows;
}

// Function to compare runtimes
void compareDotProductRuntimes(const DoubleMatrix& mat1, const DoubleMatrix& mat2,
                     const CryptoContext<DCRTPoly>& cc, const KeyPair<DCRTPoly>& keys) {
    // Measure time for unencrypted dot product
    auto start = high_resolution_clock::now();
    DoubleMatrix result = dotProductMatrix(mat1, mat2);
    auto end = high_resolution_clock::now();
    auto duration_unencrypted = duration_cast<microseconds>(end - start).count();

    // Prepare encrypted inputs
    cout << "Encrypting matrix 1" << endl;
    vector<Ciphertext<DCRTPoly>> encMat1 = encryptRows(keys, mat1, cc);
    vector<vector<Ciphertext<DCRTPoly>>> batches;
    for (const auto& ct : encMat1) batches.push_back({ct});

    // Measure time for encrypted dot product
    cout << "Starting encrypted dot product" << endl;
    start = high_resolution_clock::now();
    vector<Ciphertext<DCRTPoly>> encResult = matVec(cc, batches, mat2);
    end = high_resolution_clock::now();
    auto duration_encrypted = duration_cast<microseconds>(end - start).count();

    // Check the encrypted result against the plaintext one
    double maxError = 0.0;
    for (size_t n = 0; n < encResult.size(); ++n) {
        Plaintext plaintext;
        cc->Decrypt(keys.secretKey, encResult[n], &plaintext);
        plaintext->SetLength(kSlots);
        DoubleMatrix rows = unpackBlocks(plaintext->GetRealPackedValue(), kSamples, mat2[0].size());
        for (size_t s = 0; s < kSamples; ++s)
            for (size_t j = 0; j < rows[s].size(); ++j)
                maxError = max(maxError, fabs(rows[s][j] - result[n * kSamples + s][j]));
    }

    // Output the results
    cout << "Time for unencrypted dot product: " << duration_unencrypted << " microseconds" << endl;
    cout << "Time for encrypted dot product: " << duration_encrypted << " microseconds" << endl;
    cout << "Max |encrypted - plaintext|: " << maxError << endl;
}

int main() {
    int rows = 512;
    int cols = 512;
    double mean = 0.0;
    double stddev = 1.0;

    // Generate random matrices
    DoubleMatrix mat1 = generateRandomMatrix(rows, cols, mean, stddev);
    DoubleMatrix mat2 = generateRandomMatrix(cols, rows, mean, stddev);

    // Setup CryptoContext and generate keys
    uint32_t multDepth = 5;
    uint32_t scaleModSize = 50;
    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(kSlots);
    parameters.SetRingDim(32768);
    parameters.SetScalingTechnique(FIXEDMANUAL);  // rescaling is explicit in matVec
    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);

    KeyPair<DCRTPoly> keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalRotateKeyGen(keys.secretKey, rotationIndices());

    // Compare runtimes
    compareDotProductRuntimes(mat1, mat2, cc, keys);

    return 0;
}
