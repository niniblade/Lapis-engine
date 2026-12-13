#include "lapis/mcts.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <unordered_map>

namespace lapis {

namespace {

int value_to_cp(float q) {
    const double clamped = std::clamp(static_cast<double>(q), -0.9999, 0.9999);
    return static_cast<int>(std::llround(200.0 * std::log((1.0 + clamped) / (1.0 - clamped))));
}

std::int64_t compute_time_budget_ms(const chess::Board& board, const SearchLimits& limits) {
    if (limits.infinite) {
        return 0;
    }
    if (limits.movetime_ms > 0) {
        return limits.movetime_ms;
    }
    const bool white = (board.sideToMove() == chess::Color::WHITE);
    const std::int64_t rem = white ? limits.wtime_ms : limits.btime_ms;
    const std::int64_t inc = white ? limits.winc_ms : limits.binc_ms;
    if (rem <= 0) {
        return 0;
    }
    const int horizon = (limits.movestogo > 0) ? std::min(limits.movestogo, 40) : 25;
    std::int64_t budget = (rem / horizon) + (inc * 3) / 4;
    const std::int64_t max_safe = std::max<std::int64_t>(10, rem - 50);
    return std::clamp<std::int64_t>(budget, 10, max_safe);
}

bool is_repeated_hash(const std::vector<std::uint64_t>& history, std::uint64_t hash) {
    if (history.size() < 2) {
        return false;
    }
    for (std::size_t i = 0; i + 1 < history.size(); ++i) {
        if (history[i] == hash) {
            return true;
        }
    }
    return false;
}

}  // namespace

MCTSEngine::MCTSEngine(NNEvaluator& evaluator,
                       const SyzygyTablebase* syzygy,
                       MCTSConfig config)
    : evaluator_(evaluator), syzygy_(syzygy) {
    set_config(config);
}

void MCTSEngine::set_config(const MCTSConfig& config) {
    config_ = config;
    config_.batch_size = evaluator_.effective_batch_size(config.batch_size);
    config_.multi_pv = std::clamp(config.multi_pv, 1, 5);
    if (config_.c_puct <= 0.0f) {
        config_.c_puct = 1.5f;
    }
    if (config_.virtual_loss < 0.0f) {
        config_.virtual_loss = 1.0f;
    }
}

void MCTSEngine::clear_tree() {
    nodes_.clear();
    root_idx_ = kNullNode;
    root_fen_.clear();
}

void MCTSEngine::adopt_subtree(std::uint32_t old_root, const std::string& new_fen) {
    std::vector<Node> compact;
    compact.reserve(nodes_.size());

    Node root_copy = nodes_[old_root];
    root_copy.move = chess::Move::NO_MOVE;
    root_copy.virtual_loss = 0;
    root_copy.first_child = kNullNode;
    compact.push_back(root_copy);

    auto clone_children = [&](auto& self, std::uint32_t old_parent, std::uint32_t new_parent) -> void {
        const Node& op = nodes_[old_parent];
        if (!op.expanded || op.num_children == 0 || op.first_child == kNullNode) {
            compact[new_parent].first_child = kNullNode;
            compact[new_parent].num_children = 0;
            return;
        }
        const std::uint32_t new_first = static_cast<std::uint32_t>(compact.size());
        compact[new_parent].first_child = new_first;
        for (std::uint16_t i = 0; i < op.num_children; ++i) {
            Node c = nodes_[op.first_child + i];
            c.virtual_loss = 0;
            c.first_child = kNullNode;
            compact.push_back(c);
        }
        for (std::uint16_t i = 0; i < op.num_children; ++i) {
            self(self, op.first_child + i, new_first + i);
        }
    };

    clone_children(clone_children, old_root, 0);
    nodes_ = std::move(compact);
    root_idx_ = 0;
    root_fen_ = new_fen;
}

void MCTSEngine::prepare_root(const chess::Board& root_board) {
    const std::string target_fen = root_board.getFen();
    if (config_.reuse_tree && root_idx_ != kNullNode && !nodes_.empty()) {
        if (root_fen_ == target_fen) {
            return;
        }
        chess::Board b1;
        b1.setFen(root_fen_);
        const Node& r = nodes_[root_idx_];
        if (r.expanded && r.first_child != kNullNode) {
            for (std::uint16_t i = 0; i < r.num_children; ++i) {
                const std::uint32_t c1_idx = r.first_child + i;
                const Node& c1 = nodes_[c1_idx];
                chess::Board next1 = b1;
                next1.makeMove(c1.move);
                if (next1.getFen() == target_fen) {
                    adopt_subtree(c1_idx, target_fen);
                    return;
                }
                if (c1.expanded && c1.first_child != kNullNode) {
                    for (std::uint16_t j = 0; j < c1.num_children; ++j) {
                        const std::uint32_t c2_idx = c1.first_child + j;
                        const Node& c2 = nodes_[c2_idx];
                        chess::Board next2 = next1;
                        next2.makeMove(c2.move);
                        if (next2.getFen() == target_fen) {
                            adopt_subtree(c2_idx, target_fen);
                            return;
                        }
                    }
                }
            }
        }
    }

    nodes_.clear();
    nodes_.reserve(4096);
    nodes_.push_back(Node{});
    root_idx_ = 0;
    root_fen_ = target_fen;
}

bool MCTSEngine::evaluate_terminal_state(const chess::Board& board,
                                         const std::vector<std::uint64_t>& path_hashes,
                                         float& out_value) const {
    if (is_repeated_hash(path_hashes, board.hash())) {
        out_value = 0.0f;
        return true;
    }
    const auto [reason, result] = board.isGameOver();
    if (reason == chess::GameResultReason::NONE) {
        return false;
    }
    if (reason == chess::GameResultReason::CHECKMATE) {
        out_value = -1.0f;
    } else {
        out_value = 0.0f;
    }
    return true;
}

void MCTSEngine::expand_node(std::uint32_t node_idx,
                             const chess::Board& board,
                             const float* policy_logits_4162) {
    if (nodes_[node_idx].expanded) {
        return;
    }

    chess::Movelist legal;
    chess::movegen::legalmoves(legal, board);
    if (legal.empty()) {
        nodes_[node_idx].expanded = true;
        nodes_[node_idx].terminal = true;
        nodes_[node_idx].terminal_value = board.inCheck() ? -1.0f : 0.0f;
        return;
    }

    const std::uint32_t first_child = static_cast<std::uint32_t>(nodes_.size());
    const std::uint16_t count = static_cast<std::uint16_t>(legal.size());

    std::vector<float> logits(count, 0.0f);
    float max_logit = -1e30f;
    for (std::uint16_t i = 0; i < count; ++i) {
        const int a_idx = move_to_action_index(board, legal[i]);
        const float l = (a_idx >= 0 && a_idx < kNumActions) ? policy_logits_4162[a_idx] : -1e9f;
        logits[i] = l;
        if (l > max_logit) {
            max_logit = l;
        }
    }

    double exp_sum = 0.0;
    for (std::uint16_t i = 0; i < count; ++i) {
        logits[i] = std::exp(logits[i] - max_logit);
        exp_sum += static_cast<double>(logits[i]);
    }
    const float inv_sum = (exp_sum > 0.0) ? static_cast<float>(1.0 / exp_sum) : (1.0f / count);

    nodes_[node_idx].first_child = first_child;
    nodes_[node_idx].num_children = count;
    nodes_[node_idx].expanded = true;

    for (std::uint16_t i = 0; i < count; ++i) {
        Node child;
        child.move = legal[i];
        child.action_idx = move_to_action_index(board, legal[i]);
        child.prior = (exp_sum > 0.0) ? (logits[i] * inv_sum) : inv_sum;
        nodes_.push_back(child);
    }
}

void MCTSEngine::backup_path(const std::vector<std::uint32_t>& path, float leaf_value) {
    float v = leaf_value;
    for (auto it = path.rbegin(); it != path.rend(); ++it) {
        Node& n = nodes_[*it];
        n.visits += 1;
        n.value_sum += static_cast<double>(v);
        v = -v;
    }
}

std::vector<chess::Move> MCTSEngine::extract_pv(std::uint32_t start_idx, int max_len) const {
    std::vector<chess::Move> pv;
    std::uint32_t cur = start_idx;
    for (int d = 0; d < max_len && cur != kNullNode; ++d) {
        const Node& n = nodes_[cur];
        if (!n.expanded || n.num_children == 0 || n.first_child == kNullNode) {
            break;
        }
        std::uint32_t best_c = kNullNode;
        std::int32_t best_visits = -1;
        float best_prior = -1.0f;
        for (std::uint16_t i = 0; i < n.num_children; ++i) {
            const std::uint32_t c_idx = n.first_child + i;
            const Node& c = nodes_[c_idx];
            if (c.visits > best_visits || (c.visits == best_visits && c.prior > best_prior)) {
                best_visits = c.visits;
                best_prior = c.prior;
                best_c = c_idx;
            }
        }
        if (best_c == kNullNode || best_visits <= 0) {
            break;
        }
        pv.push_back(nodes_[best_c].move);
        cur = best_c;
    }
    return pv;
}

std::vector<PvLine> MCTSEngine::extract_multipv(std::uint32_t root_idx, int count, int max_len) const {
    std::vector<PvLine> lines;
    if (root_idx == kNullNode) return lines;
    const Node& r = nodes_[root_idx];
    if (!r.expanded || r.num_children == 0 || r.first_child == kNullNode) {
        return lines;
    }

    std::vector<std::uint32_t> child_indices;
    child_indices.reserve(r.num_children);
    for (std::uint16_t i = 0; i < r.num_children; ++i) {
        child_indices.push_back(r.first_child + i);
    }

    std::sort(child_indices.begin(), child_indices.end(), [&](std::uint32_t a, std::uint32_t b) {
        const Node& na = nodes_[a];
        const Node& nb = nodes_[b];
        if (na.visits != nb.visits) return na.visits > nb.visits;
        return na.prior > nb.prior;
    });

    const int limit = std::min<int>(std::clamp(count, 1, 5), static_cast<int>(child_indices.size()));
    const float fallback_root_q = (r.visits > 0) ? static_cast<float>(r.value_sum / r.visits) : 0.0f;

    for (int k = 0; k < limit; ++k) {
        const std::uint32_t c_idx = child_indices[static_cast<std::size_t>(k)];
        const Node& c = nodes_[c_idx];
        if (c.visits <= 0 && k > 0) {
            break;
        }
        PvLine line;
        line.rank = k + 1;
        line.visits = c.visits;
        const float q_root = (c.visits > 0)
                                 ? static_cast<float>(-c.value_sum / static_cast<double>(c.visits))
                                 : fallback_root_q;
        line.score_cp = value_to_cp(q_root);
        line.moves.push_back(c.move);
        auto tail = extract_pv(c_idx, std::max(1, max_len - 1));
        line.moves.insert(line.moves.end(), tail.begin(), tail.end());
        lines.push_back(std::move(line));
    }
    return lines;
}

SearchInfo MCTSEngine::build_info(std::uint32_t root_idx,
                                  std::int64_t nodes,
                                  std::int64_t elapsed_ms,
                                  std::uint64_t tbhits,
                                  int seldepth) const {
    SearchInfo info;
    info.multipv = extract_multipv(root_idx, config_.multi_pv);
    info.pv = !info.multipv.empty() ? info.multipv[0].moves : extract_pv(root_idx);
    info.depth = std::max(1, static_cast<int>(info.pv.size()));
    info.seldepth = std::max(info.depth, seldepth);
    info.nodes = nodes;
    info.time_ms = elapsed_ms;
    info.nps = (elapsed_ms > 0) ? ((nodes * 1000) / elapsed_ms) : (nodes * 1000);
    info.tbhits = tbhits;

    if (!info.multipv.empty()) {
        info.score_cp = info.multipv[0].score_cp;
    } else {
        const Node& r = nodes_[root_idx];
        const float root_q = (r.visits > 0) ? static_cast<float>(r.value_sum / r.visits) : 0.0f;
        info.score_cp = value_to_cp(root_q);
    }
    return info;
}

SearchResult MCTSEngine::search(const chess::Board& root_board,
                                const std::vector<std::uint64_t>& repetition_hashes,
                                const SearchLimits& limits,
                                const InfoCallback& on_info) {
    stop_flag_.store(false, std::memory_order_release);
    const auto start_tp = std::chrono::steady_clock::now();

    // 1. Root Syzygy tablebase check
    if (config_.use_syzygy && syzygy_ != nullptr && syzygy_->available()) {
        if (const auto tb_root = syzygy_->probe_root(root_board); tb_root.has_value()) {
            SearchResult res;
            res.best_move = tb_root->move;
            res.root_value = static_cast<float>(tb_root->value);
            res.nodes = 1;
            res.tbhits = tb_root->tbhits;
            res.from_syzygy = true;
            res.pv = {tb_root->move};
            res.multipv = {PvLine{1, value_to_cp(res.root_value), 1, res.pv}};

            if (on_info) {
                SearchInfo info;
                info.depth = 1;
                info.seldepth = 1;
                info.nodes = 1;
                info.nps = 1000;
                info.time_ms = 1;
                info.score_cp = value_to_cp(res.root_value);
                info.tbhits = res.tbhits;
                info.pv = res.pv;
                info.multipv = res.multipv;
                on_info(info);
            }
            return res;
        }
    }

    chess::Movelist root_legal;
    chess::movegen::legalmoves(root_legal, root_board);
    if (root_legal.empty()) {
        return SearchResult{};
    }

    prepare_root(root_board);

    const int effective_batch = evaluator_.effective_batch_size(config_.batch_size);
    const std::int64_t time_budget_ms = compute_time_budget_ms(root_board, limits);
    const std::int64_t node_budget = limits.infinite ? 0 : limits.nodes;

    std::vector<float> batch_planes(static_cast<std::size_t>(effective_batch) * kInputSize, 0.0f);
    std::vector<float> batch_policies(static_cast<std::size_t>(effective_batch) * kNumActions, 0.0f);
    std::vector<float> batch_values(static_cast<std::size_t>(effective_batch), 0.0f);

    std::int64_t sims_done = 0;
    std::uint64_t tbhits = 0;
    int max_seldepth = 1;
    auto last_info_tp = start_tp;

    if (!nodes_[root_idx_].expanded) {
        encode_board(root_board, batch_planes.data());
        if (evaluator_.evaluate_batch(batch_planes.data(), 1, batch_policies.data(), batch_values.data())) {
            expand_node(root_idx_, root_board, batch_policies.data());
            nodes_[root_idx_].visits += 1;
            nodes_[root_idx_].value_sum += static_cast<double>(batch_values[0]);
            sims_done += 1;
        } else {
            expand_node(root_idx_, root_board, batch_policies.data());
        }
    }

    struct PendingPath {
        std::vector<std::uint32_t> path;
        int batch_slot = -1;
    };

    std::vector<PendingPath> pending;
    pending.reserve(static_cast<std::size_t>(effective_batch));
    std::unordered_map<std::uint32_t, int> leaf_to_slot;
    leaf_to_slot.reserve(static_cast<std::size_t>(effective_batch));

    auto budget_exhausted = [&]() -> bool {
        if (stop_flag_.load(std::memory_order_acquire)) {
            return true;
        }
        if (node_budget > 0 && sims_done >= node_budget) {
            return true;
        }
        if (time_budget_ms > 0) {
            const auto now = std::chrono::steady_clock::now();
            const auto elapsed =
                std::chrono::duration_cast<std::chrono::milliseconds>(now - start_tp).count();
            if (elapsed >= time_budget_ms) {
                return true;
            }
        }
        return false;
    };

    while (!budget_exhausted()) {
        pending.clear();
        leaf_to_slot.clear();
        int batch_count = 0;

        const int target_batch = (node_budget > 0)
                                     ? static_cast<int>(std::min<std::int64_t>(effective_batch, node_budget - sims_done))
                                     : effective_batch;

        for (int b = 0; b < target_batch; ++b) {
            std::vector<std::uint32_t> path;
            path.reserve(32);
            path.push_back(root_idx_);

            chess::Board sim_board = root_board;
            std::vector<std::uint64_t> path_hashes = repetition_hashes;
            if (path_hashes.empty() || path_hashes.back() != sim_board.hash()) {
                path_hashes.push_back(sim_board.hash());
            }

            std::uint32_t cur = root_idx_;
            while (nodes_[cur].expanded && !nodes_[cur].terminal && nodes_[cur].num_children > 0) {
                const Node& parent = nodes_[cur];
                const float sqrt_parent =
                    std::sqrt(static_cast<float>(std::max(1, parent.visits + parent.virtual_loss)));

                std::uint32_t best_child = kNullNode;
                float best_ucb = -1e30f;

                for (std::uint16_t i = 0; i < parent.num_children; ++i) {
                    const std::uint32_t c_idx = parent.first_child + i;
                    const Node& c = nodes_[c_idx];
                    const float denom = static_cast<float>(c.visits + c.virtual_loss);
                    const float q_parent =
                        (denom > 0.0f)
                            ? static_cast<float>(-(c.value_sum - static_cast<double>(c.virtual_loss) * config_.virtual_loss) /
                                                 static_cast<double>(denom))
                            : 0.0f;
                    const float u = config_.c_puct * c.prior * (sqrt_parent / (1.0f + denom));
                    const float score = q_parent + u;
                    if (score > best_ucb) {
                        best_ucb = score;
                        best_child = c_idx;
                    }
                }

                if (best_child == kNullNode) {
                    break;
                }

                nodes_[best_child].virtual_loss += 1;
                path.push_back(best_child);
                sim_board.makeMove(nodes_[best_child].move);
                path_hashes.push_back(sim_board.hash());
                cur = best_child;
            }

            max_seldepth = std::max(max_seldepth, static_cast<int>(path.size()));

            float term_val = 0.0f;
            if (nodes_[cur].terminal) {
                for (std::size_t k = 1; k < path.size(); ++k) {
                    nodes_[path[k]].virtual_loss -= 1;
                }
                backup_path(path, nodes_[cur].terminal_value);
                sims_done += 1;
                continue;
            }

            if (evaluate_terminal_state(sim_board, path_hashes, term_val)) {
                nodes_[cur].expanded = true;
                nodes_[cur].terminal = true;
                nodes_[cur].terminal_value = term_val;
                for (std::size_t k = 1; k < path.size(); ++k) {
                    nodes_[path[k]].virtual_loss -= 1;
                }
                backup_path(path, term_val);
                sims_done += 1;
                continue;
            }

            if (config_.use_syzygy && syzygy_ != nullptr && syzygy_->available()) {
                if (const auto wdl = syzygy_->probe_wdl_value(sim_board); wdl.has_value()) {
                    tbhits += 1;
                    const float tb_val = static_cast<float>(*wdl);
                    nodes_[cur].expanded = true;
                    nodes_[cur].terminal = true;
                    nodes_[cur].terminal_value = tb_val;
                    for (std::size_t k = 1; k < path.size(); ++k) {
                        nodes_[path[k]].virtual_loss -= 1;
                    }
                    backup_path(path, tb_val);
                    sims_done += 1;
                    continue;
                }
            }

            int slot = -1;
            const auto found = leaf_to_slot.find(cur);
            if (found != leaf_to_slot.end()) {
                slot = found->second;
            } else {
                slot = batch_count++;
                leaf_to_slot.emplace(cur, slot);
                encode_board(sim_board, batch_planes.data() + static_cast<std::size_t>(slot) * kInputSize);
            }
            pending.push_back(PendingPath{std::move(path), slot});
        }

        if (batch_count > 0) {
            const bool ok = evaluator_.evaluate_batch(
                batch_planes.data(), batch_count, batch_policies.data(), batch_values.data());

            for (auto& item : pending) {
                for (std::size_t k = 1; k < item.path.size(); ++k) {
                    nodes_[item.path[k]].virtual_loss -= 1;
                }
                const std::uint32_t leaf_idx = item.path.back();
                if (ok) {
                    if (!nodes_[leaf_idx].expanded) {
                        chess::Board leaf_board = root_board;
                        for (std::size_t k = 1; k < item.path.size(); ++k) {
                            leaf_board.makeMove(nodes_[item.path[k]].move);
                        }
                        expand_node(leaf_idx,
                                    leaf_board,
                                    batch_policies.data() + static_cast<std::size_t>(item.batch_slot) * kNumActions);
                    }
                    backup_path(item.path, batch_values[item.batch_slot]);
                } else {
                    backup_path(item.path, 0.0f);
                }
                sims_done += 1;
            }
        }

        if (on_info && config_.info_interval_ms > 0) {
            const auto now = std::chrono::steady_clock::now();
            const auto since_last =
                std::chrono::duration_cast<std::chrono::milliseconds>(now - last_info_tp).count();
            if (since_last >= config_.info_interval_ms) {
                const auto total_ms =
                    std::chrono::duration_cast<std::chrono::milliseconds>(now - start_tp).count();
                on_info(build_info(root_idx_, sims_done, total_ms, tbhits, max_seldepth));
                last_info_tp = now;
            }
        }
    }

    const Node& r = nodes_[root_idx_];
    chess::Move chosen = root_legal[0];
    std::int32_t best_visits = -1;
    float best_prior = -1.0f;
    float best_child_q = 0.0f;

    if (r.expanded && r.first_child != kNullNode) {
        for (std::uint16_t i = 0; i < r.num_children; ++i) {
            const Node& c = nodes_[r.first_child + i];
            if (c.visits > best_visits || (c.visits == best_visits && c.prior > best_prior)) {
                best_visits = c.visits;
                best_prior = c.prior;
                chosen = c.move;
                best_child_q = (c.visits > 0) ? static_cast<float>(-c.value_sum / c.visits) : 0.0f;
            }
        }
    }

    const auto end_tp = std::chrono::steady_clock::now();
    const auto total_ms = std::max<std::int64_t>(
        1, std::chrono::duration_cast<std::chrono::milliseconds>(end_tp - start_tp).count());

    if (on_info) {
        on_info(build_info(root_idx_, sims_done, total_ms, tbhits, max_seldepth));
    }

    SearchResult out;
    out.best_move = chosen;
    out.root_value = (best_visits > 0) ? best_child_q
                                       : ((r.visits > 0) ? static_cast<float>(r.value_sum / r.visits) : 0.0f);
    out.nodes = sims_done;
    out.tbhits = tbhits;
    out.from_syzygy = false;
    out.multipv = extract_multipv(root_idx_, config_.multi_pv);
    out.pv = !out.multipv.empty() ? out.multipv[0].moves : extract_pv(root_idx_);
    if (out.pv.empty()) {
        out.pv.push_back(chosen);
    }
    return out;
}

}  // namespace lapis
