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

// Encrypted dot product. encMat1 holds mat1 column by column (ciphertext k packs column k, one row per
// slot), so column j of the product is a weighted sum of ciphertexts with the plaintext column j of
// mat2: no rotations, and every output column is independent, so OpenMP splits them across cores.
vector<Ciphertext<DCRTPoly>> encryptedDotProductMatrix(const CryptoContext<DCRTPoly>& cc,
                                                       const vector<Ciphertext<DCRTPoly>>& encMat1,
                                                       const vector<vector<double>>& mat2) {
    vector<Ciphertext<DCRTPoly>> encResult(mat2[0].size());
#pragma omp parallel for
    for (size_t j = 0; j < encResult.size(); ++j) {
        vector<double> column(mat2.size());
        for (size_t k = 0; k < mat2.size(); ++k) column[k] = mat2[k][j];
        encResult[j] = weightedSum(cc, encMat1, column);
    }
    return encResult;
}

// Function to convert matrix to ciphertext
vector<Ciphertext<DCRTPoly>> convertToEncrypted(const KeyPair<DCRTPoly>& keys,
                                                const vector<vector<double>>& matrix,
                                                const CryptoContext<DCRTPoly>& cc) {
    vector<Ciphertext<DCRTPoly>> encMatrix(matrix.size());
#pragma omp parallel for
    for (size_t i = 0; i < matrix.size(); ++i) {
        Plaintext plaintext = cc->MakeCKKSPackedPlaintext(matrix[i]);
        encMatrix[i] = cc->Encrypt(keys.publicKey, plaintext);
    }
    return encMatrix;
}

// Function to compare runtimes
void compareDotProductRuntimes(const vector<vector<double>>& mat1, const vector<vector<double>>& mat2,
                     const CryptoContext<DCRTPoly>& cc, const KeyPair<DCRTPoly>& keys) {
    // Measure time for unencrypted dot product
    auto start = high_resolution_clock::now();
    vector<vector<double>> result = dotProductMatrix(mat1, mat2);
    auto end = high_resolution_clock::now();
    auto duration_unencrypted = duration_cast<microseconds>(end - start).count();

    // Prepare encrypted inputs
    cout << "Encrypting matrix 1" << endl;
    vector<Ciphertext<DCRTPoly>> encMat1 = convertToEncrypted(keys, transposeMatrix(mat1), cc);

    // Measure time for encrypted dot product
    cout << "Starting encrypted dot product" << endl;
    start = high_resolution_clock::now();
    vector<Ciphertext<DCRTPoly>> encResult = encryptedDotProductMatrix(cc, encMat1, mat2);
    end = high_resolution_clock::now();
    auto duration_encrypted = duration_cast<microseconds>(end - start).count();

    // Check the first column of the encrypted result against the plaintext one
    Plaintext column;
    cc->Decrypt(keys.secretKey, encResult[0], &column);
    column->SetLength(mat1.size());
    double maxError = 0.0;
    for (size_t i = 0; i < mat1.size(); ++i) {
        maxError = max(maxError, fabs(column->GetRealPackedValue()[i] - result[i][0]));
    }

    // Output the results
    cout << "Time for unencrypted dot product: " << duration_unencrypted << " microseconds" << endl;
    cout << "Time for encrypted dot product: " << duration_encrypted << " microseconds" << endl;
    cout << "Max |encrypted - plaintext| in column 0: " << maxError << endl;
}

int main() {
    int rows = 512;
    int cols = 512;
    double mean = 0.0;
    double stddev = 1.0;

    // Generate random matrices
    vector<vector<double>> mat1 = generateRandomMatrix(rows, cols, mean, stddev);
    vector<vector<double>> mat2 = generateRandomMatrix(cols, rows, mean, stddev);

    // Setup CryptoContext and generate keys
    uint32_t multDepth = 5;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 1024;
    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetRingDim(32768);
    parameters.SetScalingTechnique(FIXEDMANUAL);  // see weightedSum in ckks_ops.h
    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);

    KeyPair<DCRTPoly> keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    // Compare runtimes
    compareDotProductRuntimes(mat1, mat2, cc, keys);

    return 0;
}
