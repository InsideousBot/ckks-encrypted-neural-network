//
// Created by Smaran Manchala on 8/2/24.
//
#include <iostream>
#include <fstream>
#include <cmath>
#include "Operations.h"
#include "MNISTReader.h"
#include <chrono>
#include <filesystem>
#include <thread>
#include <mutex>

using namespace std;
using namespace chrono;
namespace fs = filesystem;

vector<vector<double>> forward_hidden_layer(const vector<vector<double>>& inputs,
                                            const vector<vector<double>>& weights, const vector<vector<double>>& biases) {
    vector<vector<double>> outputs = dotProductMatrix(inputs, weights);
    outputs = addBias(outputs, biases);
    return outputs;
}

vector<vector<double>> forward_relu(const vector<vector<double>>& inputs,
                                    const vector<double>& chebyshev_coefficients, double chebyshev_a, double chebyshev_b) {
    return apply_chebyshev_relu(inputs, chebyshev_coefficients, chebyshev_a, chebyshev_b);
}

vector<vector<double>> forward_output_layer(const vector<vector<double>>& inputs,
                                            const vector<vector<double>>& weights, const vector<vector<double>>& biases) {
    vector<vector<double>> outputs = dotProductMatrix(inputs, weights);
    outputs = addBias(outputs, biases);
    return outputs;
}

vector<vector<double>> forward_softmax(const vector<vector<double>>& logits) {
    vector<vector<double>> outputs = apply_softmax_approx(logits);
    return outputs;
}

pair<double, double> test(const vector<vector<double>>& weights1, const vector<vector<double>>& bias1,
                          const vector<vector<double>>& weights2, const vector<vector<double>>& bias2,
                          const vector<double>& chebyshev_relu_coefficients, double chebyshev_a, double chebyshev_b,
                          const vector<vector<double>>& testImages, const vector<int>& testLabels) {
    // Forward pass through the hidden layer
    vector<vector<double>> hidden_layer_outputs = forward_hidden_layer(testImages, weights1, bias1);

    // Apply the ReLU activation function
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

    // Initializing Weights and Biases (He initialisation: N(0, 1) weights overflow the Chebyshev interval and give NaN loss)
    vector<vector<double>> weights1 = generateRandomMatrix(input_length, neurons, 0.0, sqrt(2.0 / input_length));
    vector<vector<double>> bias1 = generateZeroMatrix(1, neurons);
    vector<vector<double>> weights2 = generateRandomMatrix(neurons, num_outputs, 0.0, sqrt(2.0 / neurons));
    vector<vector<double>> bias2 = generateZeroMatrix(1, num_outputs);

    // Training loop
    for (int epoch = 0; epoch < epochs; ++epoch) {
        double epoch_loss = 0.0;
        double epoch_accuracy = 0.0;
        int batches = 0;
        for (int i = 0; i < numberOfImages; i += batch_size, ++batches) {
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
            vector<vector<double>> dweights2, dbiases2;
            vector<vector<double>> dinputs2 = backward_layer(dSoftmaxCrossEntropyInputs, relu_outputs, weights2, dweights2, dbiases2);

            vector<vector<double>> dSigmoidInputs = backward_sigmoid(dinputs2, hidden_layer_outputs, chebyshev_sigmoid_coefficients, chebyshev_a, chebyshev_b);

            vector<vector<double>> dweights1, dbiases1;
            backward_layer(dSigmoidInputs, inputs, weights1, dweights1, dbiases1);

            update_params(weights2, dweights2, bias2, dbiases2, learning_rate);
            update_params(weights1, dweights1, bias1, dbiases1, learning_rate);
        }
        epoch_loss /= batches;
        epoch_accuracy /= batches;

        // Test the model
        tie(final_test_loss, final_test_accuracy) = test(weights1, bias1, weights2, bias2, chebyshev_relu_coefficients, chebyshev_a, chebyshev_b, testImages, testLabels);
        lock_guard<mutex> guard(console_mutex);
        cout << "Epoch " << epoch + 1 << " of " << epochs << " - Loss: " << epoch_loss << ", Accuracy: " << epoch_accuracy
             << " - Test Loss: " << final_test_loss << ", Test Accuracy: " << final_test_accuracy << endl;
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
    const int num_networks = 10;
    const double learning_rate = 0.001;

    for (int i = 1; i + 1 < argc; i += 2) {
        if (string(argv[i]) == "--samples") samples = stoi(argv[i + 1]);
        else if (string(argv[i]) == "--epochs") epochs = stoi(argv[i + 1]);
    }

    // Generate ReLU Chebyshev coefficients
    vector<double> chebyshev_relu_coefficients = generate_chebyshev_coefficients_relu(degree, chebyshev_a, chebyshev_b);

    // Generate Sigmoid Chebyshev coefficients
    vector<double> chebyshev_sigmoid_coefficients = generate_chebyshev_coefficients_sigmoid(degree, chebyshev_a, chebyshev_b);

    // Load MNIST data (first `samples` images of each set)
    vector<vector<double>> trainImages, testImages;
    vector<int> trainLabels, testLabels;
    loadMNIST(samples, trainImages, trainLabels, testImages, testLabels);

    {
        lock_guard<mutex> guard(console_mutex);
        cout << "MNIST data loaded: " << trainImages.size() << " train, " << testImages.size() << " test" << endl;
    }

    run_and_save_training(batch_size, epochs, trainImages, trainLabels, testImages, testLabels, input_length, neurons,
                          num_outputs, chebyshev_relu_coefficients, chebyshev_sigmoid_coefficients, chebyshev_a, chebyshev_b, learning_rate, num_networks);

    return 0;
}
