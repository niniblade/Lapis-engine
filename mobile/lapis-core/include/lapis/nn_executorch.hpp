#pragma once

#include <memory>
#include <string>
#include "lapis/nn_evaluator.hpp"

namespace lapis {

class ExecuTorchEvaluator final : public NNEvaluator {
public:
    explicit ExecuTorchEvaluator(const std::string& pte_path);
    ~ExecuTorchEvaluator() override;

    ExecuTorchEvaluator(const ExecuTorchEvaluator&) = delete;
    ExecuTorchEvaluator& operator=(const ExecuTorchEvaluator&) = delete;

    [[nodiscard]] bool is_loaded() const noexcept;
    [[nodiscard]] const std::string& error_message() const noexcept { return error_msg_; }

    bool evaluate_batch(const float* planes_bx1152,
                        int batch_size,
                        float* out_policy_bx4162,
                        float* out_value_bx1) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string error_msg_;
};

}  // namespace lapis
