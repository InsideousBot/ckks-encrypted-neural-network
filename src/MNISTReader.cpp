//
// Created by Smaran Manchala on 8/2/24.
//
#include "MNISTReader.h"
#include <fstream>
#include <iostream>
#include <cstdlib>

using namespace std;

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


void loadMNIST(int samples, vector<vector<double>>& trainImages, vector<int>& trainLabels,
               vector<vector<double>>& testImages, vector<int>& testLabels) {
    const char* env = getenv("MNIST_DIR");
    string dir = env ? env : "data/mnist";
    int numberOfImages, numberOfLabels, imageSize;

    trainImages = readMNISTImages(dir + "/train-images-idx3-ubyte", numberOfImages, imageSize);
    trainLabels = readMNISTLabels(dir + "/train-labels-idx1-ubyte", numberOfLabels);
    if (numberOfImages != numberOfLabels) {
        cerr << "Number of images and labels do not match!" << endl;
        exit(1);
    }
    testImages = readMNISTImages(dir + "/t10k-images-idx3-ubyte", numberOfImages, imageSize);
    testLabels = readMNISTLabels(dir + "/t10k-labels-idx1-ubyte", numberOfLabels);
    if (numberOfImages != numberOfLabels) {
        cerr << "Number of images and labels do not match!" << endl;
        exit(1);
    }

    if (samples < (int)trainImages.size()) {
        trainImages.resize(samples);
        trainLabels.resize(samples);
    }
    if (samples < (int)testImages.size()) {
        testImages.resize(samples);
        testLabels.resize(samples);
    }
}
