//
// Created by Smaran Manchala on 7/15/24.
//
#include "Operations.h"
#include <random>
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <numeric>

using namespace std;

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

vector<vector<double>> transposeMatrix(const vector<vector<double>>& matrix) {
    int rows = matrix.size();
    int cols = matrix[0].size();

    vector<vector<double>> transposed(cols, vector<double>(rows, 0));

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            transposed[j][i] = matrix[i][j];
        }
    }

    return transposed;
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

vector<vector<double>> addBias(const vector<vector<double>>& matrix, const vector<vector<double>>& bias) {
    int batchSize = matrix.size();
    int neurons = matrix[0].size();

    if (bias.size() != 1 || bias[0].size() != neurons) {
        throw invalid_argument("Bias dimensions must be 1 x neurons.");
    }

    vector<vector<double>> result = matrix;

    for (int i = 0; i < batchSize; ++i) {
        for (int j = 0; j < neurons; ++j) {
            result[i][j] += bias[0][j];
        }
    }

    return result;
}

vector<double> softmax_approx(const vector<double>& logits) {
    vector<double> poly_approx(logits.size());

    // Polynomial approximation for each logit
    transform(logits.begin(), logits.end(), poly_approx.begin(), [](double logit) {
        return 1.0 + logit + 0.5 * logit * logit;
    });

    double sum_approx = accumulate(poly_approx.begin(), poly_approx.end(), 0.0);

    // Normalizing to get probabilities
    vector<double> probabilities(logits.size());
    transform(poly_approx.begin(), poly_approx.end(), probabilities.begin(), [sum_approx](double approx) {
        return approx / sum_approx;
    });

    return probabilities;
}

// Function to apply softmax approximation to each row of a 2D matrix
vector<vector<double>> apply_softmax_approx(const vector<vector<double>>& matrix) {
    vector<vector<double>> result(matrix.size(), vector<double>(matrix[0].size()));
    for (size_t i = 0; i < matrix.size(); ++i) {
        result[i] = softmax_approx(matrix[i]);
    }
    return result;
}


// Taylor series approximation of the natural logarithm function
double taylor_log(double x) {
    double y = x - 1;
    return y - (y * y / 2) + (y * y * y / 3) - (y * y * y * y / 4);
}

// Function to calculate the cross-entropy loss for each sample
vector<double> cross_entropy_loss_forward(const vector<vector<double>>& y_pred, const vector<int>& y_true) {
    size_t samples = y_pred.size();
    vector<double> losses(samples);

    for (size_t i = 0; i < samples; ++i) {
        double correct_confidence = y_pred[i][y_true[i]];
        losses[i] = -taylor_log(correct_confidence);
    }

    return losses;
}

// Function to calculate the mean loss over a batch
double calculate_mean_loss(const vector<double>& sample_losses) {
    double sum_loss = 0.0;
    for (double loss : sample_losses) {
        sum_loss += loss;
    }
    return sum_loss / sample_losses.size();
}

vector<vector<double>> sumMatrixColumns(const vector<vector<double>>& matrix) {
    int rows = matrix.size();
    int cols = matrix[0].size();
    vector<vector<double>> columnSums(1, vector<double>(cols, 0.0));

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            columnSums[0][j] += matrix[i][j];
        }
    }

    return columnSums;
}

// Helper function to generate Chebyshev nodes
vector<double> chebyshev_nodes(int n) {
    vector<double> nodes(n);
    for (int k = 0; k < n; ++k) {
        nodes[k] = cos((2.0 * k + 1) / (2.0 * n) * M_PI);
    }
    return nodes;
}

// Helper function to compute Chebyshev coefficients
vector<double> compute_chebyshev_coefficients(int degree, const vector<double>& nodes, function<double(double)> func, double a, double b) {
    int n = nodes.size();
    vector<double> f_values(n);
    for (int i = 0; i < n; ++i) {
        double x_mapped = 0.5 * (nodes[i] * (b - a) + (a + b));
        f_values[i] = func(x_mapped);
    }

    vector<double> coefficients(degree + 1, 0.0);
    for (int k = 0; k <= degree; ++k) {
        double sum = 0.0;
        for (int j = 0; j < n; ++j) {
            sum += f_values[j] * cos(k * acos(nodes[j]));
        }
        coefficients[k] = (2.0 / n) * sum;
    }
    coefficients[0] /= 2.0;
    return coefficients;
}

// Generate Chebyshev coefficients for the sigmoid function
vector<double> generate_chebyshev_coefficients_sigmoid(int degree, double a, double b) {
    auto sigmoid = [](double x) { return 1 / (1 + exp(-x)); };
    vector<double> nodes = chebyshev_nodes(degree + 1);
    return compute_chebyshev_coefficients(degree, nodes, sigmoid, a, b);
}

// Generate Chebyshev coefficients for the ReLU function
vector<double> generate_chebyshev_coefficients_relu(int degree, double a, double b) {
    auto relu = [](double x) { return max(0.0, x); };
    vector<double> nodes = chebyshev_nodes(degree + 1);
    return compute_chebyshev_coefficients(degree, nodes, relu, a, b);
}

// Helper function to apply Chebyshev approximation
double chebyshev_approx(double x, const vector<double>& coefficients, double a, double b) {
    int degree = coefficients.size() - 1;
    double x_mapped = (2.0 * (x - a) / (b - a)) - 1.0;
    double sum = coefficients[0];
    double T_prev = 1.0;
    double T_curr = x_mapped;

    for (int k = 1; k <= degree; ++k) {
        double T_next = 2 * x_mapped * T_curr - T_prev;
        sum += coefficients[k] * T_curr;
        T_prev = T_curr;
        T_curr = T_next;
    }

    return sum;
}

// Helper function to apply Chebyshev approximation to a matrix
vector<vector<double>> apply_chebyshev_approx(const vector<vector<double>>& matrix, const vector<double>& coefficients, double a, double b) {
    vector<vector<double>> result(matrix.size(), vector<double>(matrix[0].size()));

    for (size_t i = 0; i < matrix.size(); ++i) {
        for (size_t j = 0; j < matrix[i].size(); ++j) {
            result[i][j] = chebyshev_approx(matrix[i][j], coefficients, a, b);
        }
    }

    return result;
}

// Apply Chebyshev approximation for the sigmoid function
vector<vector<double>> chebyshev_sigmoid_approx(const vector<vector<double>>& inputs, const vector<double>& coefficients, double a, double b) {
    return apply_chebyshev_approx(inputs, coefficients, a, b);
}

// Apply Chebyshev approximation for the ReLU function
vector<vector<double>> apply_chebyshev_relu(const vector<vector<double>>& matrix, const vector<double>& coefficients, double a, double b) {
    return apply_chebyshev_approx(matrix, coefficients, a, b);
}


double calculate_accuracy(const vector<vector<double>>& outputs, const vector<int>& labels) {
    int correct_predictions = 0;
    for (size_t i = 0; i < outputs.size(); ++i) {
        auto max_elem = max_element(outputs[i].begin(), outputs[i].end());
        int predicted_label = distance(outputs[i].begin(), max_elem);
        if (predicted_label == labels[i]) {
            ++correct_predictions;
        }
    }
    return static_cast<double>(correct_predictions) / outputs.size();
}

vector<vector<double>> backward_softmax_cross_entropy(const vector<vector<double>>& dvalues, const vector<int>& y_true) {
    int samples = dvalues.size();
    int labels = dvalues[0].size();

    // Initialize the gradient matrix
    vector<vector<double>> dinputs = dvalues;

    // Calculate gradient
    for (int i = 0; i < samples; ++i) {
        dinputs[i][y_true[i]] -= 1.0;
    }

    // Normalize gradient
    for (int i = 0; i < samples; ++i) {
        for (int j = 0; j < labels; ++j) {
            dinputs[i][j] /= samples;
        }
    }
    return dinputs;
}

vector<vector<double>> backward_layer(const vector<vector<double>>& dvalues,
                                      const vector<vector<double>>& inputs,
                                      const vector<vector<double>>& weights,
                                      vector<vector<double>>& dweights,
                                      vector<vector<double>>& dbiases) {
    // Calculate gradients on parameters
    dweights = dotProductMatrix(transposeMatrix(inputs), dvalues);
    dbiases = sumMatrixColumns(dvalues);  // Sum along the samples axis

    // Calculate gradient on values
    vector<vector<double>> dinputs = dotProductMatrix(dvalues, transposeMatrix(weights));

    return dinputs;
}

vector<vector<double>> backward_sigmoid(const vector<vector<double>>& dvalues, const vector<vector<double>>& inputs,
                                        const vector<double>& chebyshev_coefficients, double chebyshev_a, double chebyshev_b) {
    vector<vector<double>> sigmoid_approx = chebyshev_sigmoid_approx(inputs, chebyshev_coefficients, chebyshev_a, chebyshev_b);
    vector<vector<double>> dinputs(dvalues.size(), vector<double>(dvalues[0].size(), 0.0));

    for (size_t i = 0; i < dinputs.size(); ++i) {
        for (size_t j = 0; j < dinputs[0].size(); ++j) {
            dinputs[i][j] = dvalues[i][j] * sigmoid_approx[i][j];
        }
    }
    return dinputs;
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
