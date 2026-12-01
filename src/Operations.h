//
// Created by Smaran Manchala on 8/2/24.
//
#ifndef MATRIX_OPERATIONS_H
#define MATRIX_OPERATIONS_H

#include <vector>

using namespace std;

vector<vector<double>> dotProductMatrix(const vector<vector<double>>& mat1, const vector<vector<double>>& mat2);
vector<vector<double>> transposeMatrix(const vector<vector<double>>& matrix);
vector<vector<double>> generateRandomMatrix(int rows, int cols, double mean = 0.0, double stddev = 1.0);
vector<vector<double>> generateZeroMatrix(int rows, int cols);
vector<vector<double>> addBias(const vector<vector<double>>& matrix, const vector<vector<double>>& bias);
vector<vector<double>> apply_softmax_approx(const vector<vector<double>>& matrix);
vector<double> cross_entropy_loss_forward(const vector<vector<double>>& y_pred, const vector<int>& y_true);
double calculate_mean_loss(const vector<double>& sample_losses);
vector<vector<double>> sumMatrixColumns(const vector<vector<double>>& matrix);
vector<double> generate_chebyshev_coefficients_sigmoid(int degree, double a, double b);
vector<double> generate_chebyshev_coefficients_relu(int degree, double a, double b);
vector<vector<double>> chebyshev_sigmoid_approx(const vector<vector<double>>& inputs, const vector<double>& coefficients, double a, double b);
vector<vector<double>> apply_chebyshev_relu(const vector<vector<double>>& matrix, const vector<double>& coefficients, double a, double b);
double calculate_accuracy(const vector<vector<double>>& outputs, const vector<int>& labels);
vector<vector<double>> backward_softmax_cross_entropy(const vector<vector<double>>& dvalues, const vector<int>& y_true);
vector<vector<double>> backward_layer(const vector<vector<double>>& dvalues, const vector<vector<double>>& inputs,
                                      const vector<vector<double>>& weights, vector<vector<double>>& dweights,
                                      vector<vector<double>>& dbiases);
vector<vector<double>> backward_sigmoid(const vector<vector<double>>& dvalues, const vector<vector<double>>& inputs,
                                        const vector<double>& chebyshev_coefficients, double chebyshev_a, double chebyshev_b);
void update_params(vector<vector<double>>& weights, vector<vector<double>>& dweights,
                   vector<vector<double>>& biases, vector<vector<double>>& dbiases, double learning_rate);
#endif // MATRIX_OPERATIONS_H
