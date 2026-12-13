#include "lapis/nn_executorch.hpp"

#include <cstring>

#ifdef LAPIS_ENABLE_EXECUTORCH
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#endif

namespace lapis {

#ifdef LAPIS_ENABLE_EXECUTORCH

struct ExecuTorchEvaluator::Impl {
    explicit Impl(const std::string& path)
        : module(path, executorch::extension::Module::LoadMode::MmapUseMlockIgnoreErrors) {}
    executorch::extension::Module module;
};

ExecuTorchEvaluator::ExecuTorchEvaluator(const std::string& pte_path) {
    if (pte_path.empty()) {
        error_msg_ = "Empty .pte model path";
        return;
    }
    try {
        impl_ = std::make_unique<Impl>(pte_path);
        const auto err = impl_->module.load();
        if (err != executorch::runtime::Error::Ok) {
            error_msg_ = "ExecuTorch Module::load failed with error code " +
                         std::to_string(static_cast<int>(err));
            impl_.reset();
        }
    } catch (const std::exception& ex) {
        error_msg_ = ex.what();
        impl_.reset();
    }
}

ExecuTorchEvaluator::~ExecuTorchEvaluator() = default;

bool ExecuTorchEvaluator::is_loaded() const noexcept {
    return impl_ != nullptr;
}

bool ExecuTorchEvaluator::evaluate_batch(const float* planes_bx1152,
                                         int batch_size,
                                         float* out_policy_bx4162,
                                         float* out_value_bx1) {
    if (!impl_ || !planes_bx1152 || !out_policy_bx4162 || !out_value_bx1 || batch_size <= 0) {
        return false;
    }

    // Chunk automatically so XNNPACK never sees B > kMaxBatchSize (15).
    int offset = 0;
    while (offset < batch_size) {
        const int cur_b = std::min(batch_size - offset, kMaxBatchSize);
        auto* in_ptr = const_cast<float*>(planes_bx1152 + static_cast<std::size_t>(offset) * kInputSize);

        auto input_tensor = executorch::extension::from_blob(
            in_ptr,
            {cur_b, kInputPlanes, 8, 8},
            executorch::aten::ScalarType::Float);

        auto result = impl_->module.forward(input_tensor);
        if (!result.ok()) {
            error_msg_ = "ExecuTorch forward failed with error code " +
                         std::to_string(static_cast<int>(result.error()));
            return false;
        }

        const auto& outputs = result.get();
        if (outputs.size() < 2 || !outputs[0].isTensor() || !outputs[1].isTensor()) {
            error_msg_ = "Unexpected ExecuTorch output structure";
            return false;
        }

        const auto& policy_t = outputs[0].toTensor();
        const auto& value_t = outputs[1].toTensor();
        if (policy_t.numel() != static_cast<ssize_t>(cur_b * kNumActions) ||
            value_t.numel() != static_cast<ssize_t>(cur_b)) {
            error_msg_ = "Unexpected ExecuTorch output tensor dimensions";
            return false;
        }

        std::memcpy(out_policy_bx4162 + static_cast<std::size_t>(offset) * kNumActions,
                    policy_t.const_data_ptr<float>(),
                    static_cast<std::size_t>(cur_b * kNumActions) * sizeof(float));
        std::memcpy(out_value_bx1 + offset,
                    value_t.const_data_ptr<float>(),
                    static_cast<std::size_t>(cur_b) * sizeof(float));

        offset += cur_b;
    }
    return true;
}

#else

struct ExecuTorchEvaluator::Impl {};

ExecuTorchEvaluator::ExecuTorchEvaluator(const std::string&)
    : error_msg_("lapis_core compiled without LAPIS_ENABLE_EXECUTORCH=ON") {}

ExecuTorchEvaluator::~ExecuTorchEvaluator() = default;

bool ExecuTorchEvaluator::is_loaded() const noexcept {
    return false;
}

bool ExecuTorchEvaluator::evaluate_batch(const float*, int, float*, float*) {
    return false;
}

#endif

}  // namespace lapis
