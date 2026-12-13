#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "chess.hpp"
#include "lapis/nn_evaluator.hpp"
#include "lapis/syzygy.hpp"

namespace lapis {

struct MCTSConfig {
    float c_puct = 1.5f;
    int batch_size = kDefaultBatchSize;  // Clamped to [1, 15]
    float virtual_loss = 1.0f;
    bool reuse_tree = true;
    bool use_syzygy = true;
    int info_interval_ms = 200;
    int multi_pv = 1;  // Clamped to [1, 5]
};

struct SearchLimits {
    std::int64_t nodes = 0;
    std::int64_t movetime_ms = 0;
    std::int64_t wtime_ms = 0;
    std::int64_t btime_ms = 0;
    std::int64_t winc_ms = 0;
    std::int64_t binc_ms = 0;
    int movestogo = 0;
    bool infinite = false;
};

struct PvLine {
    int rank = 1;
    int score_cp = 0;
    std::int32_t visits = 0;
    std::vector<chess::Move> moves;
};

struct SearchInfo {
    int depth = 0;
    int seldepth = 0;
    std::int64_t nodes = 0;
    std::int64_t nps = 0;
    std::int64_t time_ms = 0;
    int score_cp = 0;
    bool is_mate = false;
    int mate_in = 0;
    std::uint64_t tbhits = 0;
    std::vector<chess::Move> pv;
    std::vector<PvLine> multipv;
};

struct SearchResult {
    chess::Move best_move = chess::Move::NO_MOVE;
    float root_value = 0.0f;  // [-1, 1] from root side-to-move perspective
    std::int64_t nodes = 0;
    std::uint64_t tbhits = 0;
    bool from_syzygy = false;
    std::vector<chess::Move> pv;
    std::vector<PvLine> multipv;
};

using InfoCallback = std::function<void(const SearchInfo&)>;

class MCTSEngine {
public:
    MCTSEngine(NNEvaluator& evaluator,
               const SyzygyTablebase* syzygy = nullptr,
               MCTSConfig config = {});

    void set_config(const MCTSConfig& config);
    [[nodiscard]] const MCTSConfig& config() const noexcept { return config_; }

    void set_syzygy(const SyzygyTablebase* syzygy) noexcept { syzygy_ = syzygy; }

    void clear_tree();
    void stop() noexcept { stop_flag_.store(true, std::memory_order_release); }

    SearchResult search(const chess::Board& root_board,
                        const std::vector<std::uint64_t>& repetition_hashes,
                        const SearchLimits& limits,
                        const InfoCallback& on_info = nullptr);

private:
    static constexpr std::uint32_t kNullNode = 0xFFFFFFFFu;

    struct Node {
        chess::Move move = chess::Move::NO_MOVE;
        int action_idx = -1;
        float prior = 0.0f;
        std::int32_t visits = 0;
        std::int32_t virtual_loss = 0;
        double value_sum = 0.0;  // Accumulated from THIS node's side-to-move perspective
        std::uint32_t first_child = kNullNode;
        std::uint16_t num_children = 0;
        bool expanded = false;
        bool terminal = false;
        float terminal_value = 0.0f;  // From THIS node's side-to-move perspective
    };

    void prepare_root(const chess::Board& root_board);
    void adopt_subtree(std::uint32_t new_root_idx, const std::string& new_fen);
    bool evaluate_terminal_state(const chess::Board& board,
                                 const std::vector<std::uint64_t>& path_hashes,
                                 float& out_value) const;
    void expand_node(std::uint32_t node_idx,
                     const chess::Board& board,
                     const float* policy_logits_4162);
    void backup_path(const std::vector<std::uint32_t>& path, float leaf_value);
    std::vector<chess::Move> extract_pv(std::uint32_t start_idx, int max_len = 32) const;
    std::vector<PvLine> extract_multipv(std::uint32_t root_idx, int count, int max_len = 16) const;
    SearchInfo build_info(std::uint32_t root_idx,
                          std::int64_t nodes,
                          std::int64_t elapsed_ms,
                          std::uint64_t tbhits,
                          int seldepth) const;

    NNEvaluator& evaluator_;
    const SyzygyTablebase* syzygy_ = nullptr;
    MCTSConfig config_{};
    std::atomic<bool> stop_flag_{false};

    std::vector<Node> nodes_;
    std::uint32_t root_idx_ = kNullNode;
    std::string root_fen_;
};

}  // namespace lapis
