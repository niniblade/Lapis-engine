#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "lapis/encoder.hpp"
#include "lapis/nn_executorch.hpp"
#include "parity_fixture.hpp"

namespace {

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::cerr << "FAIL: " << __FILE__ << ":" << __LINE__ << " (" << #cond << "): " \
                      << (msg) << "\n";                                                    \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

std::string find_file(const std::vector<std::string>& candidates) {
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c)) {
            return std::filesystem::canonical(c).string();
        }
    }
    return {};
}

}  // namespace

int main() {
    const std::string pte_path = find_file({
        "mobile/fixtures/lapis_xnnpack.pte",
        "../../mobile/fixtures/lapis_xnnpack.pte",
        "checkpoints/lapis_xnnpack.pte",
        "../../checkpoints/lapis_xnnpack.pte",
    });
    const std::string bin_path = find_file({
        "mobile/fixtures/parity_100.bin",
        "../../mobile/fixtures/parity_100.bin",
    });

    CHECK(!bin_path.empty(), "Could not locate mobile/fixtures/parity_100.bin");
    CHECK(!pte_path.empty(), "Could not locate exported .pte model file");

    lapis::ExecuTorchEvaluator eval(pte_path);
    CHECK(eval.is_loaded(), "ExecuTorchEvaluator failed to load: " + eval.error_message());

    const auto rows = lapis::test_fixture::load_parity_fixture(bin_path);
    CHECK(rows.size() == 100, "Expected 100 fixture rows");

    // Read reference float32 logits (section 2) and values (section 3) from LAPISPA1 binary
    std::ifstream ifs(bin_path, std::ios::binary);
    CHECK(ifs.good(), "Failed to open fixture binary");
    ifs.seekg(12 + 2 * 8);
    std::uint32_t logits_off = 0, logits_len = 0, val_off = 0, val_len = 0;
    ifs.read(reinterpret_cast<char*>(&logits_off), 4);
    ifs.read(reinterpret_cast<char*>(&logits_len), 4);
    ifs.read(reinterpret_cast<char*>(&val_off), 4);
    ifs.read(reinterpret_cast<char*>(&val_len), 4);

    std::vector<float> ref_logits(100 * lapis::kNumActions);
    std::vector<float> ref_values(100);
    ifs.seekg(logits_off);
    ifs.read(reinterpret_cast<char*>(ref_logits.data()), logits_len);
    ifs.seekg(val_off);
    ifs.read(reinterpret_cast<char*>(ref_values.data()), val_len);

    // Verify batch sizes 1, 8, and 15 across all 100 positions
    for (int batch_size : {1, 8, 15}) {
        float max_logit_diff = 0.0f;
        float max_val_diff = 0.0f;
        int argmax_matches = 0;

        for (std::size_t start = 0; start < rows.size(); start += static_cast<std::size_t>(batch_size)) {
            const int cur_b = static_cast<int>(
                std::min<std::size_t>(static_cast<std::size_t>(batch_size), rows.size() - start));
            std::vector<float> in_buf(static_cast<std::size_t>(cur_b) * lapis::kInputSize);
            std::vector<float> out_pol(static_cast<std::size_t>(cur_b) * lapis::kNumActions);
            std::vector<float> out_val(static_cast<std::size_t>(cur_b));

            for (int b = 0; b < cur_b; ++b) {
                std::memcpy(in_buf.data() + static_cast<std::size_t>(b) * lapis::kInputSize,
                            rows[start + b].x_f32.data(),
                            lapis::kInputSize * sizeof(float));
            }

            CHECK(eval.evaluate_batch(in_buf.data(), cur_b, out_pol.data(), out_val.data()),
                  "evaluate_batch failed");

            for (int b = 0; b < cur_b; ++b) {
                const std::size_t row_idx = start + b;
                const float* got_p = out_pol.data() + static_cast<std::size_t>(b) * lapis::kNumActions;
                const float* exp_p = ref_logits.data() + row_idx * lapis::kNumActions;

                for (int a = 0; a < lapis::kNumActions; ++a) {
                    max_logit_diff = std::max(max_logit_diff, std::abs(got_p[a] - exp_p[a]));
                }
                max_val_diff = std::max(max_val_diff, std::abs(out_val[b] - ref_values[row_idx]));

                int best_got = -1, best_exp = -1;
                float best_got_v = -1e30f, best_exp_v = -1e30f;
                for (int idx : rows[row_idx].indices) {
                    if (got_p[idx] > best_got_v) {
                        best_got_v = got_p[idx];
                        best_got = idx;
                    }
                    if (exp_p[idx] > best_exp_v) {
                        best_exp_v = exp_p[idx];
                        best_exp = idx;
                    }
                }
                if (best_got == best_exp) {
                    argmax_matches += 1;
                }
            }
        }

        CHECK(max_logit_diff < 1e-4f, "Logit max_abs_diff >= 1e-4");
        CHECK(max_val_diff < 1e-4f, "Value max_abs_diff >= 1e-4");
        CHECK(argmax_matches == 100, "Legal argmax agreement < 100/100");
        std::cout << "  batch=" << batch_size << ": logit_diff=" << max_logit_diff
                  << " val_diff=" << max_val_diff << " argmax=" << argmax_matches << "/100\n";
    }

    std::cout << "PASS test_nn_parity\n";
    return 0;
}
