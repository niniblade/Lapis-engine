#pragma once

#include <algorithm>
#include "lapis/encoder.hpp"

namespace lapis {

// ExecuTorch 1.5.1 XNNPACK dynamic batch ceiling recorded in mobile/fixtures/manifest.json.
inline constexpr int kMaxBatchSize = 15;
inline constexpr int kDefaultBatchSize = 8;

class NNEvaluator {
public:
    virtual ~NNEvaluator() = default;

    [[nodiscard]] virtual int max_batch_size() const noexcept { return kMaxBatchSize; }

    [[nodiscard]] int effective_batch_size(int requested) const noexcept {
        const int upper = std::clamp(max_batch_size(), 1, kMaxBatchSize);
        return std::clamp(requested, 1, upper);
    }

    // Evaluates batch_size positions:
    //   planes_bx1152:    float[batch_size * kInputSize]   (row-major [B, 18, 8, 8])
    //   out_policy_bx4162: float[batch_size * kNumActions] (raw policy logits [B, 4162])
    //   out_value_bx1:    float[batch_size]                (scalar value in [-1, 1])
    virtual bool evaluate_batch(const float* planes_bx1152,
                                int batch_size,
                                float* out_policy_bx4162,
                                float* out_value_bx1) = 0;
};

}  // namespace lapis
