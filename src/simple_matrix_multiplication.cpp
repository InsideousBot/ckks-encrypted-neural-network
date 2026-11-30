//
// Created by Smaran Manchala on 7/12/24.
//
#define PROFILE
#include <iostream>
#include <chrono>
#include <fstream>
#include "openfhe.h"

using namespace std;
using namespace lbcrypto;

int main()
{
    uint32_t multDepth = 5;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;
    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    vector<double> testVec = {1, 2, 3, 4, 5, 6, 7, 8};
    Plaintext test = cc->MakeCKKSPackedPlaintext(testVec);
    Ciphertext<DCRTPoly> testEnc = cc->Encrypt(keys.publicKey, test);
    auto finalResult = cc->EvalAdd(testEnc, 5);
    Plaintext res;
    cc->Decrypt(keys.secretKey, finalResult, &res);
    cout << res << endl;
    cout << "Welcome to Matrix Multiplication" << endl;
    cout << "Do you want Scalar(0) or Tradition(1) Matrix Multiplication?" << endl;
    int choice;
    cin >> choice;
    if(choice == 0)
    {
        cout << "You have chosen Scalar Multiplication" << endl;
        int row1, col1;
        double mult;
        cout << "How many rows?" << endl;
        cin >> row1;
        cout << "How many columns" << endl;
        cin >> col1;
        cout << "What is the multiplier?" << endl;
        cin >> mult;
        vector<double> multiplier = {mult};
        Plaintext multPlaintext = cc->MakeCKKSPackedPlaintext(multiplier);
        auto multCipher = cc->Encrypt(keys.publicKey, multPlaintext);
        vector<vector<double>> matrix1(row1, vector<double>(col1));
        vector<Plaintext> plxt1(row1);
        cout << "Enter all the values in the Matrix in order (From Top-Left to Bottom-Right)" << endl;
        for(int i = 0; i < row1; i++)
        {
            for(int j = 0; j < col1; j++)
            {
                cin >> matrix1[i][j];
            }
            plxt1[i] = cc->MakeCKKSPackedPlaintext(matrix1[i]);
        }
        for(int i = 0; i < row1; i++)
        {
            auto preCipher = cc->Encrypt(keys.publicKey, plxt1[i]);
            auto postCipher = cc->EvalMult(preCipher, mult);
            Plaintext result;
            cc->Decrypt(keys.secretKey, postCipher, &result);
            cout << result << endl;
        }
        for(int i = 0; i < row1; i++)
        {
            for(int j = 0; j < col1; j++)
            {
                cout << mult * matrix1[i][j] << " ";
            }
            cout << endl;
        }
    }
    else
    {
        cout << "You have chosen Traditional Matrix Multiplication" << endl;
        int row1, col1, row2, col2;
        cout << "How many rows for Matrix 1?" << endl;
        cin >> row1;
        cout << "How many columns for Matrix 1?" << endl;
        cin >> col1;
        cout << "How many rows for Matrix 2?" << endl;
        cin >> row2;
        cout << "How many columns for Matrix 2?" << endl;
        cin >> col2;
        if(col1 != row2)
        {
            cout << "Incompatible Multiplication" << endl;
            return 0;
        }
        vector<vector<double>> matrix1(row1, vector<double>(col1));
        vector<vector<double>> matrix2(col2, vector<double>(row2));
        vector<vector<double>> matrix3(row1, vector<double>(col2));
        vector<Plaintext> plxt1(row1);
        vector<Plaintext> plxt2(col2);
        vector<Ciphertext<DCRTPoly>> enc1(row1);
        vector<Ciphertext<DCRTPoly>> enc2(col2);
        cout << "Enter all the values in the Matrix 1 in order (From Top-Left to Bottom-Right)" << endl;
        for(int i = 0; i < row1; i++)
        {
            for(int j = 0; j < col1; j++)
            {
                cin >> matrix1[i][j];
            }
            plxt1[i] = cc->MakeCKKSPackedPlaintext(matrix1[i]);
            enc1[i] = cc->Encrypt(keys.publicKey, plxt1[i]);
        }
        cout << "Enter all the values in the Matrix 2 in order (From Top-Left to Bottom-Right)" << endl;
        for(int i = 0; i < col2; i++)
        {
            for(int j = 0; j < row2; j++)
            {
                cin >> matrix2[i][j];
            }
            plxt2[i] = cc->MakeCKKSPackedPlaintext(matrix2[i]);
            enc2[i] = cc->Encrypt(keys.publicKey, plxt2[i]);
        }
        for(int i = 1; i < batchSize; i++)
        {
            cc->EvalRotateKeyGen(keys.secretKey, {i});
        }
        for(int i = 0; i < row1; i++)
        {
            for(int j = 0; j < col2; j++)
            {
                auto tempMult = cc->EvalMult(enc1[i], enc2[j]);
                auto tempMultRotate = tempMult;
                for(int v = 1; v < batchSize; v++)
                {
                    auto tempRot = cc->EvalRotate(tempMult, v);
                    tempMultRotate = cc->EvalAdd(tempRot, tempMultRotate);
                }
                Plaintext result;
                cc->Decrypt(keys.secretKey, tempMultRotate, &result);
                cout << result << endl;
            }
        }
        for(int i = 0; i < row1; i++)
        {
            for(int j = 0; j < col2; j++)
            {
                Ciphertext<DCRTPoly> encResult = cc->EvalInnerProduct(enc1[i], enc2[j], batchSize);
                Plaintext result;
                cc->Decrypt(keys.secretKey, encResult, &result);
                cout << result << endl;
            }
        }
        for(int i = 0; i < row1; i++)
        {
            for(int j = 0; j < col2; j++)
            {
                int val = 0;
                for(int v = 0; v < row2; v++)
                {
                    val += matrix1[i][v] * matrix2[j][v];
                }
                matrix3[i][j] = val;
            }
        }
        for(int i = 0; i < row1; i++)
        {
            for(int j = 0; j < col2; j++)
            {

                cout << matrix3[i][j] << " ";
            }
            cout << endl;
        }

    }
}


