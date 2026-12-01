//
// Created by Smaran Manchala on 8/5/24.
//
#include <iostream>
#include <chrono>
#include <cmath>
#include "openfhe.h"
#include "ckks_ops.h"
#include "Operations.h"
#include "MNISTReader.h"

using namespace std;
using namespace chrono;
using namespace lbcrypto;

// Packing: one ciphertext per feature, one slot per sample of the batch. A layer is then a
// weighted sum of ciphertexts with plaintext weights and needs no rotations.
// Every loop below is over independent ciphertexts, so OpenMP splits it across cores.

CryptoContext<DCRTPoly> setupCryptoContext(uint32_t batchSize) {
    uint32_t multDepth = 7;  // weighted sum (1) + degree-10 Chebyshev ReLU (5) + weighted sum (1)
    uint32_t scaleModSize = 50;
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

    return cc;
}

// samples x features matrix -> one ciphertext per feature
vector<Ciphertext<DCRTPoly>> encryptBatch(const CryptoContext<DCRTPoly>& cc, const PublicKey<DCRTPoly>& publicKey,
                                          const vector<vector<double>>& batch) {
    vector<vector<double>> features = transposeMatrix(batch);
    vector<Ciphertext<DCRTPoly>> encrypted(features.size());
#pragma omp parallel for
    for (size_t i = 0; i < features.size(); ++i) {
        encrypted[i] = cc->Encrypt(publicKey, cc->MakeCKKSPackedPlaintext(features[i]));
    }
    return encrypted;
}

// one ciphertext per feature -> samples x features matrix
vector<vector<double>> decryptBatch(const CryptoContext<DCRTPoly>& cc, const PrivateKey<DCRTPoly>& secretKey,
                                    const vector<Ciphertext<DCRTPoly>>& encrypted, size_t samples) {
    vector<vector<double>> features(encrypted.size());
#pragma omp parallel for
    for (size_t i = 0; i < encrypted.size(); ++i) {
        Plaintext plaintext;
        cc->Decrypt(secretKey, encrypted[i], &plaintext);
        plaintext->SetLength(samples);
        features[i] = plaintext->GetRealPackedValue();
    }
    return transposeMatrix(features);
}

// outputs[j] = sum_i inputs[i] * weights[i][j] + bias[j], with plaintext weights and bias
vector<Ciphertext<DCRTPoly>> encryptedLayer(const CryptoContext<DCRTPoly>& cc, const vector<Ciphertext<DCRTPoly>>& inputs,
                                            const vector<vector<double>>& weights, const vector<vector<double>>& bias) {
    vector<Ciphertext<DCRTPoly>> outputs(weights[0].size());
#pragma omp parallel for
    for (size_t j = 0; j < outputs.size(); ++j) {
        vector<double> column(weights.size());
        for (size_t i = 0; i < weights.size(); ++i) column[i] = weights[i][j];
        Ciphertext<DCRTPoly> sum = weightedSum(cc, inputs, column);
        cc->RescaleInPlace(sum);
        outputs[j] = cc->EvalAdd(sum, bias[0][j]);
    }
    return outputs;
}

// ReLU approximation using Chebyshev
vector<Ciphertext<DCRTPoly>> reluApprox(const CryptoContext<DCRTPoly>& cc, const vector<Ciphertext<DCRTPoly>>& inputs,
                                        const vector<double>& coefficients, double a, double b) {
    // OpenFHE evaluates c0/2 + sum c_k T_k, while generate_chebyshev_coefficients_* already halved c0
    vector<double> openfheCoefficients = coefficients;
    openfheCoefficients[0] *= 2;
    vector<Ciphertext<DCRTPoly>> outputs(inputs.size());
#pragma omp parallel for
    for (size_t i = 0; i < inputs.size(); ++i) {
        outputs[i] = cc->EvalChebyshevSeries(inputs[i], openfheCoefficients, a, b);
    }
    return outputs;
}

struct Forward {
    vector<vector<double>> hidden, relu, logits;  // decrypted, samples x neurons / neurons / outputs
};

// Encrypted forward pass: inputs stay encrypted through both layers and the activation; only the results are decrypted.
Forward forward(const CryptoContext<DCRTPoly>& cc, const KeyPair<DCRTPoly>& keys, const vector<vector<double>>& images,
                const vector<vector<double>>& weights1, const vector<vector<double>>& bias1,
                const vector<vector<double>>& weights2, const vector<vector<double>>& bias2,
                const vector<double>& chebyshev_relu_coefficients, double chebyshev_a, double chebyshev_b) {
    vector<Ciphertext<DCRTPoly>> encInputs = encryptBatch(cc, keys.publicKey, images);
    vector<Ciphertext<DCRTPoly>> encHidden = encryptedLayer(cc, encInputs, weights1, bias1);
    vector<Ciphertext<DCRTPoly>> encRelu = reluApprox(cc, encHidden, chebyshev_relu_coefficients, chebyshev_a, chebyshev_b);
    vector<Ciphertext<DCRTPoly>> encLogits = encryptedLayer(cc, encRelu, weights2, bias2);
    return {decryptBatch(cc, keys.secretKey, encHidden, images.size()),
            decryptBatch(cc, keys.secretKey, encRelu, images.size()),
            decryptBatch(cc, keys.secretKey, encLogits, images.size())};
}

// Self-check: the same forward pass in plaintext, to measure the CKKS + Chebyshev error on the logits.
vector<vector<double>> plaintextLogits(const vector<vector<double>>& images,
                                       const vector<vector<double>>& weights1, const vector<vector<double>>& bias1,
                                       const vector<vector<double>>& weights2, const vector<vector<double>>& bias2,
                                       const vector<double>& chebyshev_relu_coefficients, double chebyshev_a, double chebyshev_b) {
    vector<vector<double>> hidden = addBias(dotProductMatrix(images, weights1), bias1);
    vector<vector<double>> relu = apply_chebyshev_relu(hidden, chebyshev_relu_coefficients, chebyshev_a, chebyshev_b);
    return addBias(dotProductMatrix(relu, weights2), bias2);
}

int main(int argc, char** argv) {
    int neurons = 512;
    int input_length = 784;
    int batch_size = 32;
    int epochs = 15;
    int samples = 60000;
    const int degree = 10;
    const double chebyshev_a = -60.0;
    const double chebyshev_b = 60.0;
    const int num_outputs = 10;
    const double learning_rate = 0.001;

    for (int i = 1; i + 1 < argc; i += 2) {
        if (string(argv[i]) == "--samples") samples = stoi(argv[i + 1]);
        else if (string(argv[i]) == "--epochs") epochs = stoi(argv[i + 1]);
    }

    vector<double> chebyshev_relu_coefficients = generate_chebyshev_coefficients_relu(degree, chebyshev_a, chebyshev_b);
    vector<double> chebyshev_sigmoid_coefficients = generate_chebyshev_coefficients_sigmoid(degree, chebyshev_a, chebyshev_b);

    vector<vector<double>> trainImages, testImages;
    vector<int> trainLabels, testLabels;
    loadMNIST(samples, trainImages, trainLabels, testImages, testLabels);
    cout << "MNIST data loaded: " << trainImages.size() << " train, " << testImages.size() << " test" << endl;

    // batch_size slots per ciphertext; the test set is run in batches of the same size
    CryptoContext<DCRTPoly> cc = setupCryptoContext(batch_size);
    KeyPair<DCRTPoly> keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cout << "CKKS ring dimension " << cc->GetRingDimension() << ", batch " << batch_size << endl;

    // He initialisation: N(0, 1) weights overflow the Chebyshev interval and give NaN loss
    vector<vector<double>> weights1 = generateRandomMatrix(input_length, neurons, 0.0, sqrt(2.0 / input_length));
    vector<vector<double>> bias1 = generateZeroMatrix(1, neurons);
    vector<vector<double>> weights2 = generateRandomMatrix(neurons, num_outputs, 0.0, sqrt(2.0 / neurons));
    vector<vector<double>> bias2 = generateZeroMatrix(1, num_outputs);

    auto start_time = high_resolution_clock::now();
    int numberOfImages = trainImages.size();
    for (int epoch = 0; epoch < epochs; ++epoch) {
        double epoch_loss = 0.0;
        double epoch_accuracy = 0.0;
        int batches = 0;
        for (int i = 0; i < numberOfImages; i += batch_size, ++batches) {
            vector<vector<double>> inputs(trainImages.begin() + i, trainImages.begin() + min(i + batch_size, numberOfImages));
            vector<int> batch_labels(trainLabels.begin() + i, trainLabels.begin() + min(i + batch_size, numberOfImages));

            // Forward pass on ciphertexts
            Forward f = forward(cc, keys, inputs, weights1, bias1, weights2, bias2, chebyshev_relu_coefficients, chebyshev_a, chebyshev_b);
            if (epoch == 0 && i == 0) {
                vector<vector<double>> expected = plaintextLogits(inputs, weights1, bias1, weights2, bias2, chebyshev_relu_coefficients, chebyshev_a, chebyshev_b);
                double maxError = 0.0;
                for (size_t r = 0; r < expected.size(); ++r)
                    for (size_t c = 0; c < expected[r].size(); ++c)
                        maxError = max(maxError, fabs(expected[r][c] - f.logits[r][c]));
                cout << "Max |encrypted - plaintext| logit on the first batch: " << maxError << endl;
            }
            vector<vector<double>> softmax_outputs = apply_softmax_approx(f.logits);

            epoch_loss += calculate_mean_loss(cross_entropy_loss_forward(softmax_outputs, batch_labels));
            epoch_accuracy += calculate_accuracy(softmax_outputs, batch_labels);

            // Backward pass on the decrypted activations, as in the plaintext network
            vector<vector<double>> dSoftmaxCrossEntropyInputs = backward_softmax_cross_entropy(softmax_outputs, batch_labels);
            vector<vector<double>> dweights2, dbiases2;
            vector<vector<double>> dinputs2 = backward_layer(dSoftmaxCrossEntropyInputs, f.relu, weights2, dweights2, dbiases2);
            vector<vector<double>> dSigmoidInputs = backward_sigmoid(dinputs2, f.hidden, chebyshev_sigmoid_coefficients, chebyshev_a, chebyshev_b);
            vector<vector<double>> dweights1, dbiases1;
            backward_layer(dSigmoidInputs, inputs, weights1, dweights1, dbiases1);

            update_params(weights2, dweights2, bias2, dbiases2, learning_rate);
            update_params(weights1, dweights1, bias1, dbiases1, learning_rate);
            cout << "Epoch " << epoch + 1 << " batch " << batches + 1 << " done" << endl;
        }
        epoch_loss /= batches;
        epoch_accuracy /= batches;

        // Test the model, one batch of ciphertexts at a time
        double test_loss = 0.0, test_accuracy = 0.0;
        int test_batches = 0;
        for (size_t i = 0; i < testImages.size(); i += batch_size, ++test_batches) {
            vector<vector<double>> inputs(testImages.begin() + i, testImages.begin() + min(i + batch_size, testImages.size()));
            vector<int> labels(testLabels.begin() + i, testLabels.begin() + min(i + batch_size, testImages.size()));
            Forward f = forward(cc, keys, inputs, weights1, bias1, weights2, bias2, chebyshev_relu_coefficients, chebyshev_a, chebyshev_b);
            vector<vector<double>> softmax_outputs = apply_softmax_approx(f.logits);
            test_loss += calculate_mean_loss(cross_entropy_loss_forward(softmax_outputs, labels));
            test_accuracy += calculate_accuracy(softmax_outputs, labels);
        }
        cout << "Epoch " << epoch + 1 << " of " << epochs << " - Loss: " << epoch_loss << ", Accuracy: " << epoch_accuracy
             << " - Test Loss: " << test_loss / test_batches << ", Test Accuracy: " << test_accuracy / test_batches << endl;
    }
    auto duration = duration_cast<seconds>(high_resolution_clock::now() - start_time).count();
    cout << "Training Time: " << duration << " seconds" << endl;
    return 0;
}
