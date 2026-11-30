#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include "openfhe.h"

using namespace std;
using namespace chrono;
using namespace lbcrypto;

// Function to generate a random matrix
vector<vector<double>> generateRandomMatrix(int rows, int cols, double mean, double stddev) {
    vector<vector<double>> matrix(rows, vector<double>(cols));

    random_device rd;
    mt19937 gen(rd());
    normal_distribution<> d(mean, stddev);

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            matrix[i][j] = d(gen);
        }
    }

    return matrix;
}

// Unencrypted dot product function
vector<vector<double>> dotProductMatrix(const vector<vector<double>>& mat1, const vector<vector<double>>& mat2) {
    int rows1 = mat1.size();
    int cols1 = mat1[0].size();
    int cols2 = mat2[0].size();

    vector<vector<double>> result(rows1, vector<double>(cols2, 0));

    for (int i = 0; i < rows1; ++i) {
        for (int j = 0; j < cols2; ++j) {
            for (int k = 0; k < cols1; ++k) {
                result[i][j] += mat1[i][k] * mat2[k][j];
            }
        }
    }

    return result;
}

// Encrypted dot product function
vector<Ciphertext<DCRTPoly>> encryptedDotProductMatrix(const CryptoContext<DCRTPoly>& cc,
                                                       const vector<Ciphertext<DCRTPoly>>& encMat1,
                                                       const vector<Plaintext>& mat2,
                                                       int numCols, int numRows, int batchSize,
                                                       const KeyPair<DCRTPoly>& keys) {
    cout << "Starting encrypted dot product" << endl;
    vector<Ciphertext<DCRTPoly>> encResult(numCols);
    cout << "Creating encResult" << endl;
    for(int i = 1; i < batchSize; i++)
    {
        cc->EvalRotateKeyGen(keys.secretKey, {i});
    }
    for(int i = 0; i < numRows; i++)
    {
        for(int j = 0; j < numCols; j++)
        {
            auto tempMult = cc->EvalMult(encMat1[i], mat2[j]);
            auto tempMultRotate = tempMult;
            for(int v = 1; v < batchSize; v++)
            {
                auto tempRot = cc->EvalRotate(tempMult, v);
                tempMultRotate = cc->EvalAdd(tempRot, tempMultRotate);
            }
            encResult[j] = tempMultRotate;
        }
    }
    return encResult;
}

// Function to convert matrix to ciphertext
vector<Ciphertext<DCRTPoly>> convertToEncrypted(const KeyPair<DCRTPoly>& keys,
                                                const vector<vector<double>>& matrix,
                                                const CryptoContext<DCRTPoly>& cc) {
    vector<Ciphertext<DCRTPoly>> encMatrix(matrix.size());
    for (size_t i = 0; i < matrix.size(); ++i) {
        Plaintext plaintext = cc->MakeCKKSPackedPlaintext(matrix[i]);
        encMatrix[i] = cc->Encrypt(keys.publicKey, plaintext);
    }
    return encMatrix;
}

// Function to convert matrix to plaintext
vector<Plaintext> convertToPlaintext(const vector<vector<double>>& matrix,
                                     const CryptoContext<DCRTPoly>& cc) {
    vector<Plaintext> plainMatrix(matrix.size());
    for (size_t i = 0; i < matrix.size(); ++i) {
        plainMatrix[i] = cc->MakeCKKSPackedPlaintext(matrix[i]);
    }
    return plainMatrix;
}

// Function to compare runtimes
void compareDotProductRuntimes(const vector<vector<double>>& mat1, const vector<vector<double>>& mat2,
                     const CryptoContext<DCRTPoly>& cc, const KeyPair<DCRTPoly>& keys, int numCols, int numRows, int batchSize) {
    // Measure time for unencrypted dot product
    cout << "Traditional Clock Starting" << endl;
    auto start = high_resolution_clock::now();
    vector<vector<double>> result = dotProductMatrix(mat1, mat2);
    auto end = high_resolution_clock::now();
    cout << "Traditional Clock Ending" << endl;
    auto duration_unencrypted = duration_cast<microseconds>(end - start).count();

    // Prepare encrypted inputs
    cout << "Preparing encrypted inputs" << endl;
    vector<Ciphertext<DCRTPoly>> encMat1 = convertToEncrypted(keys, mat1, cc);
    cout << "Prepaing plaintext inputs" << endl;
    vector<Plaintext> encMat2 = convertToPlaintext(mat2, cc);

    // Measure time for encrypted dot product
    cout << "Encrypted Clock Starting" << endl;
    start = high_resolution_clock::now();
    vector<Ciphertext<DCRTPoly>> encResult = encryptedDotProductMatrix(cc, encMat1, encMat2, numCols, numRows, batchSize, keys);
    end = high_resolution_clock::now();
    cout << "Encrypted Clock Ending" << endl;
    auto duration_encrypted = duration_cast<microseconds>(end - start).count();

    // Output the results
    cout << "Time for unencrypted dot product: " << duration_unencrypted << " microseconds" << endl;
    cout << "Time for encrypted dot product: " << duration_encrypted << " microseconds" << endl;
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
    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);

    KeyPair<DCRTPoly> keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    // Compare runtimes
    compareDotProductRuntimes(mat1, mat2, cc, keys, rows, rows, batchSize);

    return 0;
}
