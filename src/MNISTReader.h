//
// Created by Smaran Manchala on 8/2/24.
//
#ifndef MNIST_READER_H
#define MNIST_READER_H

#include <vector>
#include <string>

using namespace std;

vector<vector<double>> readMNISTImages(const string& filename, int& numberOfImages, int& imageSize);
vector<int> readMNISTLabels(const string& filename, int& numberOfLabels);

// Reads the first `samples` images and labels of the train and test sets from $MNIST_DIR (default data/mnist).
void loadMNIST(int samples, vector<vector<double>>& trainImages, vector<int>& trainLabels,
               vector<vector<double>>& testImages, vector<int>& testLabels);

#endif // MNIST_READER_H

