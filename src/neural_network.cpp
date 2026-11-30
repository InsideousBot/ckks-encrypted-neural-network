//
// Created by Smaran Manchala on 8/5/24.
//
#define PROFILE
#include <iostream>
#include <fstream>
#include <chrono>
#include <filesystem>
#include <random>
#include "openfhe.h"
#include <thread>
#include <mutex>

using namespace std;
using namespace chrono;
namespace fs = filesystem;
using namespace lbcrypto;

mutex file_mutex;
mutex console_mutex;

vector<vector<double>> readMNISTImages(const string& filename, int& numberOfImages, int& imageSize) {
    ifstream file(filename, ios::binary);
    if (!file.is_open()) {
        cerr << "Could not open the file: " << filename << endl;
        exit(1);
    }

    int magicNumber = 0;
    file.read(reinterpret_cast<char*>(&magicNumber), sizeof(magicNumber));
    magicNumber = __builtin_bswap32(magicNumber);

    if (magicNumber != 2051) {
        cerr << "Invalid MNIST image file!" << endl;
        exit(1);
    }

    file.read(reinterpret_cast<char*>(&numberOfImages), sizeof(numberOfImages));
    numberOfImages = __builtin_bswap32(numberOfImages);

    int rows = 0, cols = 0;
    file.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    file.read(reinterpret_cast<char*>(&cols), sizeof(cols));
    rows = __builtin_bswap32(rows);
    cols = __builtin_bswap32(cols);

    imageSize = rows * cols;
    vector<vector<double>> images(numberOfImages, vector<double>(imageSize));

    for (int i = 0; i < numberOfImages; ++i) {
        for (int j = 0; j < imageSize; ++j) {
            unsigned char pixel = 0;
            file.read(reinterpret_cast<char*>(&pixel), sizeof(pixel));
            images[i][j] = static_cast<double>(pixel) / 255.0;
        }
    }

    return images;
}

vector<int> readMNISTLabels(const string& filename, int& numberOfLabels) {
    ifstream file(filename, ios::binary);
    if (!file.is_open()) {
        cerr << "Could not open the file: " << filename << endl;
        exit(1);
    }

    int magicNumber = 0;
    file.read(reinterpret_cast<char*>(&magicNumber), sizeof(magicNumber));
    magicNumber = __builtin_bswap32(magicNumber);

    if (magicNumber != 2049) {
        cerr << "Invalid MNIST label file!" << endl;
        exit(1);
    }

    file.read(reinterpret_cast<char*>(&numberOfLabels), sizeof(numberOfLabels));
    numberOfLabels = __builtin_bswap32(numberOfLabels);

    vector<int> labels(numberOfLabels);

    for (int i = 0; i < numberOfLabels; ++i) {
        unsigned char label = 0;
        file.read(reinterpret_cast<char*>(&label), sizeof(label));
        labels[i] = static_cast<int>(label);
    }

    return labels;
}

vector<Ciphertext<DCRTPoly>> convertToEncrypted(const KeyPair<DCRTPoly>& keys,
                                                const vector<vector<double>>& matrix,
                                                const CryptoContext<DCRTPoly>& cc)
{
    vector<Ciphertext<DCRTPoly>> encMatrix(matrix.size());
    for (size_t i = 0; i < matrix.size(); ++i) {
        Plaintext plaintext = cc->MakeCKKSPackedPlaintext(matrix[i]);
        encMatrix[i] = cc->Encrypt(keys.publicKey, plaintext);
    }
    return encMatrix;
}

vector<Plaintext> convertToPlaintext(const vector<vector<double>>& matrix,
                                     const CryptoContext<DCRTPoly>& cc)
{
    vector<Plaintext> plainMatrix(matrix.size());
    for (size_t i = 0; i < matrix.size(); ++i) {
        plainMatrix[i] = cc->MakeCKKSPackedPlaintext(matrix[i]);
    }
    return plainMatrix;
}

vector<Ciphertext<DCRTPoly>> encryptedDotProductMatrix(const CryptoContext<DCRTPoly>& cc,
                                                       const vector<Ciphertext<DCRTPoly>>& encMat1,
                                                       const vector<Plaintext>& mat2,
                                                       int numCols, int numRows, int batchSize) {
    vector<Ciphertext<DCRTPoly>> encResult(numCols);
    for (int i = 0; i < numCols; i++) {
        for (int j = 0; j < numRows; j++) {
            encResult[j] = cc->EvalInnerProduct(encMat1[i], mat2[j], batchSize);
        }
    }
    return encResult;
}


vector<Ciphertext<DCRTPoly>> encryptedAddBias(const CryptoContext<DCRTPoly>& cc,
                                              const vector<Ciphertext<DCRTPoly>>& encMatrix,
                                              const vector<double>& biasVector) {
    vector<Ciphertext<DCRTPoly>> encResult(encMatrix.size());
    for (size_t i = 0; i < encMatrix.size(); ++i) {
        vector<double> temp = {biasVector[i]};
        Plaintext bias = cc->MakeCKKSPackedPlaintext(temp);
        encResult[i] = cc->EvalAdd(encMatrix[i], bias);
    }
    return encResult;
}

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

vector<vector<double>> generateZeroMatrix(int rows, int cols) {
    return vector<vector<double>>(rows, vector<double>(cols, 0.0));
}

// Helper function to generate Chebyshev nodes
vector<double> chebyshevNodes(int n) {
    vector<double> nodes(n);
    for (int k = 0; k < n; ++k) {
        nodes[k] = cos((2.0 * k + 1) / (2.0 * n) * M_PI);
    }
    return nodes;
}

// Helper function to compute Chebyshev coefficients
vector<double> computeChebyshevCoefficients(int degree, const vector<double>& nodes, function<double(double)> func, double a, double b) {
    int n = nodes.size();
    vector<double> fValues(n);
    for (int i = 0; i < n; ++i) {
        double xMapped = 0.5 * (nodes[i] * (b - a) + (a + b));
        fValues[i] = func(xMapped);
    }

    vector<double> coefficients(degree + 1, 0.0);
    for (int k = 0; k <= degree; ++k) {
        double sum = 0.0;
        for (int j = 0; j < n; ++j) {
            sum += fValues[j] * cos(k * acos(nodes[j]));
        }
        coefficients[k] = (2.0 / n) * sum;
    }
    coefficients[0] /= 2.0;
    return coefficients;
}

// Generate Chebyshev coefficients for the sigmoid function
vector<double> generateChebyshevCoefficientsSigmoid(int degree, double a, double b) {
    auto sigmoid = [](double x) { return 1 / (1 + exp(-x)); };
    vector<double> nodes = chebyshevNodes(degree + 1);
    return computeChebyshevCoefficients(degree, nodes, sigmoid, a, b);
}

// Generate Chebyshev coefficients for the ReLU function
vector<double> generateChebyshevCoefficientsReLU(int degree, double a, double b) {
    auto relu = [](double x) { return max(0.0, x); };
    vector<double> nodes = chebyshevNodes(degree + 1);
    return computeChebyshevCoefficients(degree, nodes, relu, a, b);
}

CryptoContext<DCRTPoly> setupCryptoContext() {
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

    return cc;
}

KeyPair<DCRTPoly> generateKeys(const CryptoContext<DCRTPoly>& cc) {
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    return keys;
}

vector<Ciphertext<DCRTPoly>> sigmoidApprox(const CryptoContext<DCRTPoly>& cc, const vector<Ciphertext<DCRTPoly>>& ctInputs, const vector<double>& coefficients, double a, double b) {
    vector<Ciphertext<DCRTPoly>> result(ctInputs.size());
    for (size_t i = 0; i < ctInputs.size(); ++i) {
        result[i] = cc->EvalChebyshevSeries(ctInputs[i], coefficients, a, b);
    }
    return result;
}

// ReLU approximation using Chebyshev
vector<Ciphertext<DCRTPoly>> reluApprox(const CryptoContext<DCRTPoly>& cc, const vector<Ciphertext<DCRTPoly>>& ctInputs, const vector<double>& coefficients, double a, double b) {
    vector<Ciphertext<DCRTPoly>> result(ctInputs.size());
    for (size_t i = 0; i < ctInputs.size(); ++i) {
        result[i] = cc->EvalChebyshevSeries(ctInputs[i], coefficients, a, b);
    }
    return result;
}

// Softmax approximation on ciphertexts
vector<Ciphertext<DCRTPoly>> softmaxApprox(const CryptoContext<DCRTPoly>& cc, const vector<Ciphertext<DCRTPoly>>& ctLogits, const CCParams<CryptoContextCKKSRNS> parameters) {
    vector<Ciphertext<DCRTPoly>> result(ctLogits.size());

    for (size_t i = 0; i < ctLogits.size(); ++i) {
        vector<double> coefficients = {1.0, 1.0, 0.5};
        result[i] = cc->EvalPoly(ctLogits[i], coefficients);

        auto ctSumApprox = cc->EvalSum(result[i], parameters.GetBatchSize());
        result[i] = cc->EvalMult(result[i], cc->EvalPoly(ctSumApprox, {-1.0, 1.0}));
    }

    return result;
}

// Cross-entropy loss using Chebyshev approximation on ciphertexts
vector<Ciphertext<DCRTPoly>> crossEntropyLossForward(const CryptoContext<DCRTPoly>& cc, const vector<Ciphertext<DCRTPoly>>& ctYPred, const vector<int>& yTrue, const vector<double>& logCoefficients, double a, double b) {
    size_t samples = ctYPred.size();
    vector<Ciphertext<DCRTPoly>> losses(samples);

    for (size_t i = 0; i < samples; ++i) {
        Ciphertext<DCRTPoly> correctConfidence = cc->EvalMult(ctYPred[i], 1.0);
        auto ctLogConfidence = cc->EvalChebyshevSeries(correctConfidence, logCoefficients, a, b);
        losses[i] = ctLogConfidence;
    }

    return losses;
}

double calculateAccuracy(const vector<vector<double>>& outputs, const vector<int>& labels) {
    int correctPredictions = 0;
    for (size_t i = 0; i < outputs.size(); ++i) {
        auto maxElem = max_element(outputs[i].begin(), outputs[i].end());
        int predictedLabel = distance(outputs[i].begin(), maxElem);
        if (predictedLabel == labels[i]) {
            ++correctPredictions;
        }
    }
    return static_cast<double>(correctPredictions) / outputs.size();
}

// Forward pass for hidden layer
vector<Ciphertext<DCRTPoly>> forwardHiddenLayer(const CryptoContext<DCRTPoly>& cc, const vector<Ciphertext<DCRTPoly>>& inputs, const vector<Plaintext>& weights, const vector<double>& biases, int numCols, int numRows, int batchSize) {
    vector<Ciphertext<DCRTPoly>> outputs = encryptedDotProductMatrix(cc, inputs, weights, numCols, numRows, batchSize);
    outputs = encryptedAddBias(cc, outputs, biases);
    return outputs;
}

// Forward pass for sigmoid activation function
vector<Ciphertext<DCRTPoly>> forwardSigmoid(const CryptoContext<DCRTPoly>& cc, const vector<Ciphertext<DCRTPoly>>& inputs, const vector<double>& chebyshevCoefficients, double chebyshevA, double chebyshevB) {
    vector<Ciphertext<DCRTPoly>> outputs = sigmoidApprox(cc, inputs, chebyshevCoefficients, chebyshevA, chebyshevB);
    return outputs;
}

// Forward pass for ReLU activation function
vector<Ciphertext<DCRTPoly>> forwardReLU(const CryptoContext<DCRTPoly>& cc, const vector<Ciphertext<DCRTPoly>>& inputs, const vector<double>& chebyshevCoefficients, double chebyshevA, double chebyshevB) {
    return reluApprox(cc, inputs, chebyshevCoefficients, chebyshevA, chebyshevB);
}

// Forward pass for output layer
vector<Ciphertext<DCRTPoly>> forwardOutputLayer(const CryptoContext<DCRTPoly>& cc, const vector<Ciphertext<DCRTPoly>>& inputs, const vector<Plaintext>& weights, const vector<double>& biases, int numCols, int numRows, int batchSize) {
    vector<Ciphertext<DCRTPoly>> outputs = encryptedDotProductMatrix(cc, inputs, weights, numCols, numRows, batchSize);
    outputs = encryptedAddBias(cc, outputs, biases);
    return outputs;
}

// Forward pass for softmax function
vector<Ciphertext<DCRTPoly>> forwardSoftmax(const CryptoContext<DCRTPoly>& cc, const vector<Ciphertext<DCRTPoly>>& logits, const CCParams<CryptoContextCKKSRNS> parameters) {
    vector<Ciphertext<DCRTPoly>> outputs = softmaxApprox(cc, logits, parameters);
    return outputs;
}


vector<Ciphertext<DCRTPoly>> backwardSoftmaxCrossEntropy(const CryptoContext<DCRTPoly>& cc, const vector<Ciphertext<DCRTPoly>>& dvalues, const vector<int>& yTrue) {
    int samples = dvalues.size();
    vector<Ciphertext<DCRTPoly>> dinputs = dvalues;

    // Subtract 1 from the correct class scores
    for (int i = 0; i < samples; ++i) {
        vector<double> adjustmentVector(yTrue.size(), 0.0);
        adjustmentVector[yTrue[i]] = -1.0;
        Plaintext adjustment = cc->MakeCKKSPackedPlaintext(adjustmentVector);
        dinputs[i] = cc->EvalAdd(dvalues[i], adjustment);
    }

    // Normalize gradient
    for (int i = 0; i < samples; ++i) {
        dinputs[i] = cc->EvalMult(dinputs[i], 1.0 / samples);
    }

    return dinputs;
}

vector<double> convertPlaintextToVector(const Plaintext& pt) {
    vector<complex<double>> complexValues = pt->GetCKKSPackedValue();
    vector<double> realValues(complexValues.size());

    for (size_t i = 0; i < complexValues.size(); ++i) {
        realValues[i] = complexValues[i].real();
    }

    return realValues;
}

vector<vector<double>> transposeMatrix(const vector<vector<double>>& matrix) {
    if (matrix.empty()) {
        return {};
    }

    size_t rows = matrix.size();
    size_t cols = matrix[0].size();
    vector<vector<double>> transposed(cols, vector<double>(rows));

    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            transposed[j][i] = matrix[i][j];
        }
    }

    return transposed;
}

vector<double> sumMatrixColumns(const vector<vector<double>>& matrix) {
    if (matrix.empty()) {
        return {};
    }

    size_t rows = matrix.size();
    size_t cols = matrix[0].size();
    vector<double> columnSums(cols, 0.0);

    for (size_t j = 0; j < cols; ++j) {
        for (size_t i = 0; i < rows; ++i) {
            columnSums[j] += matrix[i][j];
        }
    }

    return columnSums;
}

vector<vector<double>> dotProductMatrix(const vector<vector<double>>& mat1, const vector<vector<double>>& mat2) {
    if (mat1.empty() || mat2.empty() || mat1[0].size() != mat2.size()) {
        throw invalid_argument("Matrices dimensions do not match for dot product.");
    }

    size_t rows1 = mat1.size();
    size_t cols1 = mat1[0].size();
    size_t cols2 = mat2[0].size();

    vector<vector<double>> result(rows1, vector<double>(cols2, 0));

    for (size_t i = 0; i < rows1; ++i) {
        for (size_t j = 0; j < cols2; ++j) {
            for (size_t k = 0; k < cols1; ++k) {
                result[i][j] += mat1[i][k] * mat2[k][j];
            }
        }
    }

    return result;
}

vector<Ciphertext<DCRTPoly>> backwardLayer(const CryptoContext<DCRTPoly>& cc, const vector<Ciphertext<DCRTPoly>>& dvalues,
                                           const vector<Ciphertext<DCRTPoly>>& inputs, const vector<Plaintext>& weights,
                                           vector<Ciphertext<DCRTPoly>>& dweights, vector<Ciphertext<DCRTPoly>>& dbiases,
                                           const KeyPair<DCRTPoly>& keys) {
    // Decrypt dvalues
    vector<vector<double>> plainDvalues(dvalues.size());
    for (size_t i = 0; i < dvalues.size(); ++i) {
        Plaintext temp;
        cc->Decrypt(keys.secretKey, dvalues[i], &temp);
        plainDvalues[i] = convertPlaintextToVector(temp);
    }

    // Decrypt inputs
    vector<vector<double>> plainInputs(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        Plaintext temp;
        cc->Decrypt(keys.secretKey, inputs[i], &temp);
        plainInputs[i] = convertPlaintextToVector(temp);
    }

    // Convert weights to vectors
    vector<vector<double>> plainWeights(weights.size());
    for (size_t i = 0; i < weights.size(); ++i) {
        plainWeights[i] = convertPlaintextToVector(weights[i]);
    }

    // Calculate gradients on weights
    vector<vector<double>> transposedInputs = transposeMatrix(plainInputs);
    vector<vector<double>> plainDweights = dotProductMatrix(transposedInputs, plainDvalues);

    // Convert gradients on weights to ciphertexts
    dweights.resize(plainDweights.size());
    for (size_t i = 0; i < plainDweights.size(); ++i) {
        Plaintext temp = cc->MakeCKKSPackedPlaintext(plainDweights[i]);
        dweights[i] = cc->Encrypt(keys.publicKey, temp);
    }

    // Calculate gradients on biases
    vector<double> plainDbiases = sumMatrixColumns(plainDvalues);

    // Convert gradients on biases to ciphertexts
    dbiases.resize(plainDbiases.size());
    for (size_t i = 0; i < plainDbiases.size(); ++i) {
        Plaintext temp = cc->MakeCKKSPackedPlaintext(vector<double>{plainDbiases[i]});
        dbiases[i] = cc->Encrypt(keys.publicKey, temp);
    }

    // Calculate gradient on inputs
    vector<vector<double>> transposedWeights = transposeMatrix(plainWeights);
    vector<vector<double>> plainDinputs = dotProductMatrix(plainDvalues, transposedWeights);

    // Re-encrypt the gradients on inputs
    vector<Ciphertext<DCRTPoly>> dinputs(plainDinputs.size());
    for (size_t i = 0; i < plainDinputs.size(); ++i) {
        Plaintext temp = cc->MakeCKKSPackedPlaintext(plainDinputs[i]);
        dinputs[i] = cc->Encrypt(keys.publicKey, temp);
    }

    return dinputs;
}

vector<Ciphertext<DCRTPoly>> backwardSigmoid(const CryptoContext<DCRTPoly>& cc, const vector<Ciphertext<DCRTPoly>>& dvalues,
                                             const vector<Ciphertext<DCRTPoly>>& inputs, const vector<double>& chebyshevCoefficients,
                                             double chebyshevA, double chebyshevB) {
    vector<Ciphertext<DCRTPoly>> sigmoidApproxResults = sigmoidApprox(cc, inputs, chebyshevCoefficients, chebyshevA, chebyshevB);
    vector<Ciphertext<DCRTPoly>> dinputs(dvalues.size());

    for (size_t i = 0; i < dinputs.size(); ++i) {
        dinputs[i] = cc->EvalMult(dvalues[i], sigmoidApproxResults[i]);
    }

    return dinputs;
}

void updateParams(vector<vector<double>>& weights, vector<vector<double>>& dweights,
                  vector<vector<double>>& biases, vector<vector<double>>& dbiases, double learningRate) {
    // Update weights and biases using SGD
    if (weights.size() != dweights.size() || weights[0].size() != dweights[0].size()) {
        cerr << "Dimension mismatch between weights and dweights." << endl;
        exit(1);
    }
    if (biases.size() != dbiases.size() || biases[0].size() != dbiases[0].size()) {
        cerr << "Dimension mismatch between biases and dbiases." << endl;
        exit(1);
    }
    for (size_t i = 0; i < weights.size(); ++i) {
        for (size_t j = 0; j < weights[0].size(); ++j) {
            weights[i][j] -= learningRate * dweights[i][j];
        }
    }
    for (size_t i = 0; i < biases.size(); ++i) {
        for (size_t j = 0; j < biases[0].size(); ++j) {
            biases[i][j] -= learningRate * dbiases[i][j];
        }
    }
}

double calculateMeanLoss(const vector<double>& sample_losses) {
    double sum_loss = 0.0;
    for (double loss : sample_losses) {
        sum_loss += loss;
    }
    return sum_loss / sample_losses.size();
}

void update_params(vector<vector<double>>& weights, vector<vector<double>>& dweights,
                   vector<vector<double>>& biases, vector<vector<double>>& dbiases, double learning_rate) {
    // Update weights and biases using SGD
    if (weights.size() != dweights.size() || weights[0].size() != dweights[0].size()) {
        cerr << "Dimension mismatch between weights and dweights." << endl;
        exit(1);
    }
    if (biases.size() != dbiases.size() || biases[0].size() != dbiases[0].size()) {
        cerr << "Dimension mismatch between biases and dbiases." << endl;
        exit(1);
    }
    for (size_t i = 0; i < weights.size(); ++i) {
        for (size_t j = 0; j < weights[0].size(); ++j) {
            weights[i][j] -= learning_rate * dweights[i][j];
        }
    }
    for (size_t i = 0; i < biases.size(); ++i) {
        for (size_t j = 0; j < biases[0].size(); ++j) {
            biases[i][j] -= learning_rate * dbiases[i][j];
        }
    }
}

pair<double, double> test(const vector<vector<double>>& weights1, const vector<vector<double>>& bias1,
                          const vector<vector<double>>& weights2, const vector<vector<double>>& bias2,
                          const vector<double>& chebyshev_relu_coefficients, double chebyshev_a, double chebyshev_b,
                          const vector<vector<double>>& testImages, const vector<int>& testLabels) {
    // Forward pass through the hidden layer
    vector<vector<double>> hidden_layer_outputs = forward_hidden_layer(testImages, weights1, bias1);

    // Apply the sigmoid activation function
    vector<vector<double>> relu_outputs = forward_relu(hidden_layer_outputs, chebyshev_relu_coefficients, chebyshev_a, chebyshev_b);

    // Forward pass through the output layer
    vector<vector<double>> output_layer_outputs = forward_output_layer(relu_outputs, weights2, bias2);

    // Apply the softmax function
    vector<vector<double>> softmax_outputs = forward_softmax(output_layer_outputs);

    // Calculate the loss
    vector<double> sample_losses = cross_entropy_loss_forward(softmax_outputs, testLabels);
    double test_loss = calculate_mean_loss(sample_losses);

    // Calculate accuracy
    double test_accuracy = calculate_accuracy(softmax_outputs, testLabels);

    return make_pair(test_loss, test_accuracy);
}

struct NetworkParameters {
    vector<vector<double>> weights1;
    vector<vector<double>> bias1;
    vector<vector<double>> weights2;
    vector<vector<double>> bias2;
};

mutex file_mutex;
mutex console_mutex;

NetworkParameters train(int batch_size, int epochs,
                        vector<vector<double>>& trainImages, vector<int>& trainLabels,
                        vector<vector<double>>& testImages, vector<int>& testLabels,
                        int input_length, int neurons, int num_outputs,
                        const vector<double>& chebyshev_relu_coefficients, const vector<double>& chebyshev_sigmoid_coefficients,
                        double chebyshev_a, double chebyshev_b,
                        double learning_rate,
                        double& final_test_loss, double& final_test_accuracy) {
    int numberOfImages = trainImages.size();
    cout << "Loop starting" << endl;

    // Initializing Weights and Biases
    vector<vector<double>> weights1 = generateRandomMatrix(input_length, neurons, 0.0, 1.0);
    vector<vector<double>> bias1 = generateZeroMatrix(1, neurons);
    vector<vector<double>> weights2 = generateRandomMatrix(neurons, num_outputs, 0.0, 1.0);
    vector<vector<double>> bias2 = generateZeroMatrix(1, num_outputs);

    // Training loop
    for (int epoch = 0; epoch < epochs; ++epoch) {
        double epoch_loss = 0.0;
        double epoch_accuracy = 0.0;
        for (int i = 0; i < numberOfImages; i += batch_size) {
            // Prepare batch
            vector<vector<double>> inputs(trainImages.begin() + i, trainImages.begin() + min(i + batch_size, numberOfImages));
            vector<int> batch_labels(trainLabels.begin() + i, trainLabels.begin() + min(i + batch_size, numberOfImages));

            // Forward pass
            vector<vector<double>> hidden_layer_outputs = forward_hidden_layer(inputs, weights1, bias1);
            vector<vector<double>> relu_outputs = forward_relu(hidden_layer_outputs, chebyshev_relu_coefficients, chebyshev_a, chebyshev_b);
            vector<vector<double>> output_layer_outputs = forward_output_layer(relu_outputs, weights2, bias2);
            vector<vector<double>> softmax_outputs = forward_softmax(output_layer_outputs);

            // Calculate loss
            vector<double> sample_losses = cross_entropy_loss_forward(softmax_outputs, batch_labels);
            epoch_loss += calculate_mean_loss(sample_losses);

            // Calculate accuracy
            double batch_accuracy = calculate_accuracy(softmax_outputs, batch_labels);
            epoch_accuracy += batch_accuracy;

            // Backward pass
            vector<vector<double>> dSoftmaxCrossEntropyInputs = backward_softmax_cross_entropy(softmax_outputs, batch_labels);
            vector<vector<double>> dweights2(weights2.size(), vector<double>(weights2[0].size(), 0.0));
            vector<vector<double>> dbiases2(1, vector<double>(bias2[0].size(), 0.0));
            vector<vector<double>> dinputs2 = backward_layer(dSoftmaxCrossEntropyInputs, relu_outputs, weights2, dweights2, dbiases2);

            vector<vector<double>> dSigmoidInputs = backward_sigmoid(dinputs2, hidden_layer_outputs, chebyshev_sigmoid_coefficients, chebyshev_a, chebyshev_b);

            vector<vector<double>> dweights1(weights1.size(), vector<double>(weights1[0].size(), 0.0));
            vector<vector<double>> dbiases1(1, vector<double>(bias1[0].size(), 0.0));
            vector<vector<double>> dinputs1 = backward_layer(dSigmoidInputs, inputs, weights1, dweights1, dbiases1);

            update_params(weights2, dweights2, bias2, dbiases2, learning_rate);
            update_params(weights1, dweights1, bias1, dbiases1, learning_rate);
        }
        epoch_loss /= (numberOfImages / batch_size);
        epoch_accuracy /= (numberOfImages / batch_size);
        cout << "Epoch " << epoch + 1 << " of " << epochs << " - Loss: " << epoch_loss << ", Accuracy: " << epoch_accuracy << endl;
        // Test the model
        tie(final_test_loss, final_test_accuracy) = test(weights1, bias1, weights2, bias2, chebyshev_relu_coefficients, chebyshev_a, chebyshev_b, testImages, testLabels);
    }
    return {weights1, bias1, weights2, bias2};
}

void train_and_save(int n, int batch_size, int epochs,
                    vector<vector<double>>& trainImages, vector<int>& trainLabels,
                    vector<vector<double>>& testImages, vector<int>& testLabels,
                    int input_length, int neurons, int num_outputs,
                    const vector<double>& chebyshev_relu_coefficients, const vector<double>& chebyshev_sigmoid_coefficients,
                    double chebyshev_a, double chebyshev_b,
                    double learning_rate, int num_networks) {
    string filename = "training_results_" + to_string(n + 1) + ".txt";
    ofstream results_file(filename);
    if (!results_file.is_open()) {
        cerr << "Unable to open file for writing: " << filename << endl;
        return;
    }

    {
        lock_guard<mutex> guard(console_mutex);
        cout << "Training network " << n + 1 << " of " << num_networks << endl;
    }

    {
        lock_guard<mutex> guard(console_mutex);
        cout << "Loop starting for network " << n + 1 << endl;
    }

    auto start_time = high_resolution_clock::now();

    // Train the network
    double final_loss;
    double final_accuracy;
    NetworkParameters params = train(batch_size, epochs, trainImages, trainLabels, testImages, testLabels,
                                     input_length, neurons, num_outputs, chebyshev_relu_coefficients, chebyshev_sigmoid_coefficients,
                                     chebyshev_a, chebyshev_b, learning_rate, final_loss, final_accuracy);

    auto end_time = high_resolution_clock::now();
    auto duration = duration_cast<seconds>(end_time - start_time).count();

    // Write the results to the file
    results_file << "Training network " << n + 1 << " of " << num_networks << "\n";
    results_file << "Training Time: " << duration << " seconds\n";
    results_file << "Epochs: " << epochs << "\n";
    results_file << "Batch Size: " << batch_size << "\n";
    results_file << "Learning Rate: " << learning_rate << "\n";
    results_file << "Final Test Loss: " << final_loss << "\n";
    results_file << "Final Test Accuracy: " << final_accuracy << "\n";

    // Save final weights and biases (Do later, no print to print all)
    /*results_file << "Weights1:\n";
    for (const auto& row : params.weights1) {
        for (const auto& val : row) {
            results_file << val << " ";
        }
        results_file << "\n";
    }
    results_file << "Bias1:\n";
    for (const auto& row : params.bias1) {
        for (const auto& val : row) {
            results_file << val << " ";
        }
        results_file << "\n";
    }
    results_file << "Weights2:\n";
    for (const auto& row : params.weights2) {
        for (const auto& val : row) {
            results_file << val << " ";
        }
        results_file << "\n";
    }
    results_file << "Bias2:\n";
    for (const auto& row : params.bias2) {
        for (const auto& val : row) {
            results_file << val << " ";
        }
        results_file << "\n";
    }*/
    results_file.close();
}

void run_and_save_training(int batch_size, int epochs,
                           vector<vector<double>>& trainImages, vector<int>& trainLabels,
                           vector<vector<double>>& testImages, vector<int>& testLabels,
                           int input_length, int neurons, int num_outputs,
                           const vector<double>& chebyshev_relu_coefficients, const vector<double>& chebyshev_sigmoid_coefficients,
                           double chebyshev_a, double chebyshev_b,
                           double learning_rate = 0.001,
                           int num_networks = 10) {
    {
        lock_guard<mutex> guard(console_mutex);
        cout << "File opened" << endl;
        cout << "Current working directory: " << fs::current_path() << endl;
    }

    vector<thread> threads;
    for (int n = 0; n < num_networks; ++n) {
        threads.emplace_back(train_and_save, n, batch_size, epochs, ref(trainImages), ref(trainLabels),
                             ref(testImages), ref(testLabels), input_length, neurons, num_outputs,
                             ref(chebyshev_relu_coefficients), ref(chebyshev_sigmoid_coefficients),
                             chebyshev_a, chebyshev_b, learning_rate, num_networks);
    }

    for (auto& th : threads) {
        th.join();
    }
}


int main() {
    int neurons = 512;
    int input_length = 784;
    int batch_size = 32;
    int epochs = 15;
    const int degree = 10;
    const double chebyshev_a = -60.0;
    const double chebyshev_b = 60.0;
    const int num_outputs = 10;
    const int num_networks = 10;
    const double learning_rate = 0.001;

    // Generate ReLU Chebyshev coefficients
    vector<double> chebyshev_relu_coefficients = generate_chebyshev_coefficients_relu(degree, chebyshev_a, chebyshev_b);

    // Generate Sigmoid Chebyshev coefficients
    vector<double> chebyshev_sigmoid_coefficients = generate_chebyshev_coefficients_sigmoid(degree, chebyshev_a, chebyshev_b);

    {
        lock_guard<mutex> guard(console_mutex);
        cout << "Variables initialized" << endl;
    }

    // Load MNIST data
    string trainImagesPath = "/Users/Smaran/CLionProjects/FinalProjectFeedForwardNeuralNetwork/MNIST/train-images-idx3-ubyte/train-images-idx3-ubyte";
    string trainLabelsPath = "/Users/Smaran/CLionProjects/FinalProjectFeedForwardNeuralNetwork/MNIST/train-labels-idx1-ubyte/train-labels-idx1-ubyte";
    int numberOfImages;
    int imageSize;
    vector<vector<double>> trainImages = readMNISTImages(trainImagesPath, numberOfImages, imageSize);
    int numberOfLabels;
    vector<int> trainLabels = readMNISTLabels(trainLabelsPath, numberOfLabels);

    if (numberOfImages != numberOfLabels) {
        cerr << "Number of images and labels do not match!" << endl;
        exit(1);
    }

    string testImagesPath = "/Users/Smaran/CLionProjects/FinalProjectFeedForwardNeuralNetwork/MNIST/t10k-images-idx3-ubyte/t10k-images-idx3-ubyte";
    string testLabelsPath = "/Users/Smaran/CLionProjects/FinalProjectFeedForwardNeuralNetwork/MNIST/t10k-labels-idx1-ubyte/t10k-labels-idx1-ubyte";
    int numberOfTestImages;
    vector<vector<double>> testImages = readMNISTImages(testImagesPath, numberOfTestImages, imageSize);
    int numberOfTestLabels;
    vector<int> testLabels = readMNISTLabels(testLabelsPath, numberOfTestLabels);

    if (numberOfTestImages != numberOfTestLabels) {
        cerr << "Number of images and labels do not match!" << endl;
        exit(1);
    }

    {
        lock_guard<mutex> guard(console_mutex);
        cout << "MNIST data loaded" << endl;
    }

    run_and_save_training(batch_size, epochs, trainImages, trainLabels, testImages, testLabels, input_length, neurons, num_outputs, chebyshev_relu_coefficients, chebyshev_sigmoid_coefficients, chebyshev_a, chebyshev_b, learning_rate, num_networks);

    return 0;
}