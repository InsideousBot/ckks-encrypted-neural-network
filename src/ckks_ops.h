#ifndef CKKS_OPS_H
#define CKKS_OPS_H

#include <cmath>
#include <vector>
#include "openfhe.h"

// sum_i inputs[i] * weights[i] with plaintext weights, for a FIXEDMANUAL CKKS context. The result is not
// rescaled (noise scale degree 2). cc->EvalMult(ct, double) allocates a new polynomial per tower for every
// term, and with 784 x 512 terms per layer that serialised all threads on the allocator lock, so the
// multiply-add is done in place on the accumulator here.
inline lbcrypto::Ciphertext<lbcrypto::DCRTPoly> weightedSum(const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& cc,
                                                             const std::vector<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>& inputs,
                                                             const std::vector<double>& weights) {
    using namespace lbcrypto;
    const auto params = std::dynamic_pointer_cast<CryptoParametersCKKSRNS>(cc->GetCryptoParameters());
    const double scale = params->GetScalingFactorReal(inputs[0]->GetLevel());

    Ciphertext<DCRTPoly> sum = cc->EvalMult(inputs[0], weights[0]);  // also sets the level and scale metadata
    for (size_t i = 1; i < inputs.size(); ++i) {
        const int64_t scaled = std::llround(weights[i] * scale);
        for (size_t k = 0; k < sum->GetElements().size(); ++k) {
            const DCRTPoly& x = inputs[i]->GetElements()[k];
            DCRTPoly& y = sum->GetElements()[k];
            for (size_t t = 0; t < y.GetNumOfElements(); ++t) {
                const auto& xt = x.GetElementAtIndex(t);
                auto& yt = y.GetAllElements()[t];
                const NativeInteger q = yt.GetModulus();
                const uint64_t qv = q.ConvertToInt();
                const NativeInteger f(scaled >= 0 ? uint64_t(scaled) % qv : qv - uint64_t(-scaled) % qv);
                const NativeInteger fPrecon = f.PrepModMulConst(q);
                for (size_t n = 0; n < yt.GetLength(); ++n) {
                    yt[n].ModAddFastEq(xt[n].ModMulFastConst(f, q, fPrecon), q);  // y += f * x, in place
                }
            }
        }
    }
    return sum;
}

#endif // CKKS_OPS_H
