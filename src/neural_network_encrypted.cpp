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

// Packing: see ckks_ops.h. A batch of kSamples images is two ciphertexts (784 features in chunks of
// kBlocks); the hidden layer is one ciphertext with neuron j in block j, so one Chebyshev series
// evaluation activates all 512 neurons; the output layer is one ciphertext with logit o in block o.

CryptoContext<DCRTPoly> setupCryptoContext() {
    uint32_t multDepth = 6;  // matrix-vector (1) + degree-10 Chebyshev ReLU on [-1, 1] (4) + matrix-vector (1)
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

    return cc;
}

// one ciphertext -> samples x columns
DoubleMatrix decryptBlocks(const CryptoContext<DCRTPoly>& cc, const PrivateKey<DCRTPoly>& secretKey,
                     const Ciphertext<DCRTPoly>& ct, size_t samples, size_t columns) {
    Plaintext plaintext;
    cc->Decrypt(secretKey, ct, &plaintext);
    plaintext->SetLength(kSlots);
    return unpackBlocks(plaintext->GetRealPackedValue(), samples, columns);
}

struct Forward {
    DoubleMatrix hidden, relu, logits;  // decrypted, samples x neurons / neurons / outputs
};

// Encrypted forward pass: inputs stay encrypted through both layers and the activation; only the results are decrypted.
Forward forward(const CryptoContext<DCRTPoly>& cc, const KeyPair<DCRTPoly>& keys, const DoubleMatrix& images,
                const DoubleMatrix& weights1, const DoubleMatrix& bias1, const DoubleMatrix& weights2, const DoubleMatrix& bias2,
                const vector<double>& chebyshev_relu_coefficients, double chebyshev_a, double chebyshev_b) {
    vector<Ciphertext<DCRTPoly>> encInputs;
    for (const vector<double>& chunk : packBlocks(images)) {
        encInputs.push_back(cc->Encrypt(keys.publicKey, cc->MakeCKKSPackedPlaintext(chunk)));
    }

    // The Chebyshev series is evaluated on [-1, 1]: the affine map from [a, b] is folded into the layer's
    // weights and bias, which saves the level OpenFHE would spend on it (and so one tower everywhere).
    const double scale = 2.0 / (chebyshev_b - chebyshev_a), offset = -(chebyshev_a + chebyshev_b) / (chebyshev_b - chebyshev_a);
    DoubleMatrix scaledWeights1 = weights1;
    for (auto& row : scaledWeights1) for (double& w : row) w *= scale;
    vector<double> scaledBias1 = bias1[0];
    for (double& b : scaledBias1) b = b * scale + offset;

    Ciphertext<DCRTPoly> encHidden = matVec(cc, {encInputs}, scaledWeights1)[0];
    cc->EvalAddInPlace(encHidden, encodeBlocks(cc, scaledBias1, encHidden->GetLevel()));

    // OpenFHE evaluates c0/2 + sum c_k T_k, while generate_chebyshev_coefficients_* already halved c0
    vector<double> openfheCoefficients = chebyshev_relu_coefficients;
    openfheCoefficients[0] *= 2;
    Ciphertext<DCRTPoly> encRelu = cc->EvalChebyshevSeries(encHidden, openfheCoefficients, -1.0, 1.0);
    if (encRelu->GetNoiseScaleDeg() == 2) cc->RescaleInPlace(encRelu);

    vector<Ciphertext<DCRTPoly>> encLogits = matVecNarrow(cc, encRelu, weights2);
    for (size_t o = 0; o < encLogits.size(); ++o) cc->EvalAddInPlace(encLogits[o], bias2[0][o]);

    size_t samples = images.size(), neurons = weights1[0].size(), outputs = weights2[0].size();
    Forward f = {decryptBlocks(cc, keys.secretKey, encHidden, samples, neurons),
                 decryptBlocks(cc, keys.secretKey, encRelu, samples, neurons),
                 DoubleMatrix(samples, vector<double>(outputs))};
    for (auto& row : f.hidden) for (double& h : row) h = (h - offset) / scale;  // undo the folded map
    for (size_t o = 0; o < outputs; ++o) {
        DoubleMatrix column = decryptBlocks(cc, keys.secretKey, encLogits[o], samples, 1);
        for (size_t s = 0; s < samples; ++s) f.logits[s][o] = column[s][0];
    }
    return f;
}

// Self-check: the same forward pass in plaintext, to measure the CKKS + Chebyshev error on the logits.
DoubleMatrix plaintextLogits(const DoubleMatrix& images,
                                       const DoubleMatrix& weights1, const DoubleMatrix& bias1,
                                       const DoubleMatrix& weights2, const DoubleMatrix& bias2,
                                       const vector<double>& chebyshev_relu_coefficients, double chebyshev_a, double chebyshev_b) {
    DoubleMatrix hidden = addBias(dotProductMatrix(images, weights1), bias1);
    DoubleMatrix relu = apply_chebyshev_relu(hidden, chebyshev_relu_coefficients, chebyshev_a, chebyshev_b);
    return addBias(dotProductMatrix(relu, weights2), bias2);
}

int main(int argc, char** argv) {
    int neurons = 512;
    int input_length = 784;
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

    DoubleMatrix trainImages, testImages;
    vector<int> trainLabels, testLabels;
    loadMNIST(samples, trainImages, trainLabels, testImages, testLabels);
    cout << "MNIST data loaded: " << trainImages.size() << " train, " << testImages.size() << " test" << endl;

    // one batch of kSamples images per ciphertext; the test set is run in batches of the same size
    int batch_size = kSamples;
    CryptoContext<DCRTPoly> cc = setupCryptoContext();
    KeyPair<DCRTPoly> keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalRotateKeyGen(keys.secretKey, rotationIndices());
    cout << "CKKS ring dimension " << cc->GetRingDimension() << ", batch " << batch_size << endl;

    // He initialisation: N(0, 1) weights overflow the Chebyshev interval and give NaN loss
    DoubleMatrix weights1 = generateRandomMatrix(input_length, neurons, 0.0, sqrt(2.0 / input_length));
    DoubleMatrix bias1 = generateZeroMatrix(1, neurons);
    DoubleMatrix weights2 = generateRandomMatrix(neurons, num_outputs, 0.0, sqrt(2.0 / neurons));
    DoubleMatrix bias2 = generateZeroMatrix(1, num_outputs);

    auto start_time = high_resolution_clock::now();
    int numberOfImages = trainImages.size();
    for (int epoch = 0; epoch < epochs; ++epoch) {
        double epoch_loss = 0.0;
        double epoch_accuracy = 0.0;
        int batches = 0;
        for (int i = 0; i < numberOfImages; i += batch_size, ++batches) {
            DoubleMatrix inputs(trainImages.begin() + i, trainImages.begin() + min(i + batch_size, numberOfImages));
            vector<int> batch_labels(trainLabels.begin() + i, trainLabels.begin() + min(i + batch_size, numberOfImages));

            // Forward pass on ciphertexts
            Forward f = forward(cc, keys, inputs, weights1, bias1, weights2, bias2, chebyshev_relu_coefficients, chebyshev_a, chebyshev_b);
            if (epoch == 0 && i == 0) {
                DoubleMatrix expected = plaintextLogits(inputs, weights1, bias1, weights2, bias2, chebyshev_relu_coefficients, chebyshev_a, chebyshev_b);
                double maxError = 0.0;
                for (size_t r = 0; r < expected.size(); ++r)
                    for (size_t c = 0; c < expected[r].size(); ++c)
                        maxError = max(maxError, fabs(expected[r][c] - f.logits[r][c]));
                cout << "Max |encrypted - plaintext| logit on the first batch: " << maxError << endl;
            }
            DoubleMatrix softmax_outputs = apply_softmax_approx(f.logits);

            epoch_loss += calculate_mean_loss(cross_entropy_loss_forward(softmax_outputs, batch_labels));
            epoch_accuracy += calculate_accuracy(softmax_outputs, batch_labels);

            // Backward pass on the decrypted activations, as in the plaintext network
            DoubleMatrix dSoftmaxCrossEntropyInputs = backward_softmax_cross_entropy(softmax_outputs, batch_labels);
            DoubleMatrix dweights2, dbiases2;
            DoubleMatrix dinputs2 = backward_layer(dSoftmaxCrossEntropyInputs, f.relu, weights2, dweights2, dbiases2);
            DoubleMatrix dSigmoidInputs = backward_sigmoid(dinputs2, f.hidden, chebyshev_sigmoid_coefficients, chebyshev_a, chebyshev_b);
            DoubleMatrix dweights1, dbiases1;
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
            DoubleMatrix inputs(testImages.begin() + i, testImages.begin() + min(i + batch_size, testImages.size()));
            vector<int> labels(testLabels.begin() + i, testLabels.begin() + min(i + batch_size, testImages.size()));
            Forward f = forward(cc, keys, inputs, weights1, bias1, weights2, bias2, chebyshev_relu_coefficients, chebyshev_a, chebyshev_b);
            DoubleMatrix softmax_outputs = apply_softmax_approx(f.logits);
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
