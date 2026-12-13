#include <algorithm>
#include <cctype>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "chess.hpp"
#include "lapis/mcts.hpp"
#include "lapis/nn_executorch.hpp"
#include "lapis/syzygy.hpp"

namespace {

class UniformFallbackEvaluator final : public lapis::NNEvaluator {
public:
    bool evaluate_batch(const float*,
                        int batch_size,
                        float* out_policy_bx4162,
                        float* out_value_bx1) override {
        std::fill_n(out_policy_bx4162, static_cast<std::size_t>(batch_size) * lapis::kNumActions, 0.0f);
        std::fill_n(out_value_bx1, batch_size, 0.0f);
        return true;
    }
};

std::string trim(const std::string& s) {
    std::size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
        ++b;
    }
    std::size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {
        --e;
    }
    return s.substr(b, e - b);
}

void print_search_info(const lapis::SearchInfo& info) {
    std::ostringstream oss;
    oss << "info depth " << info.depth
        << " seldepth " << info.seldepth
        << " score cp " << info.score_cp
        << " nodes " << info.nodes
        << " nps " << info.nps
        << " time " << info.time_ms
        << " tbhits " << info.tbhits;
    if (!info.pv.empty()) {
        oss << " pv";
        for (const auto& m : info.pv) {
            oss << " " << chess::uci::moveToUci(m);
        }
    }
    std::cout << oss.str() << std::endl;
}

}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string model_path;
    std::string syzygy_path;
    lapis::MCTSConfig cfg;

    UniformFallbackEvaluator fallback_eval;
    std::unique_ptr<lapis::ExecuTorchEvaluator> et_eval;
    std::unique_ptr<lapis::SyzygyTablebase> tb;
    std::unique_ptr<lapis::MCTSEngine> engine =
        std::make_unique<lapis::MCTSEngine>(fallback_eval, nullptr, cfg);

    chess::Board board;
    std::vector<std::uint64_t> rep_hashes{board.hash()};

    std::thread worker;
    std::mutex io_mtx;

    auto join_worker = [&]() {
        if (engine) {
            engine->stop();
        }
        if (worker.joinable()) {
            worker.join();
        }
    };

    auto reload_backends = [&]() {
        join_worker();
        if (!syzygy_path.empty()) {
            tb = std::make_unique<lapis::SyzygyTablebase>(syzygy_path);
        } else {
            tb.reset();
        }

        lapis::NNEvaluator* active_eval = &fallback_eval;
        if (!model_path.empty()) {
            auto candidate = std::make_unique<lapis::ExecuTorchEvaluator>(model_path);
            if (candidate->is_loaded()) {
                et_eval = std::move(candidate);
                active_eval = et_eval.get();
            } else {
                std::cerr << "Warning: failed to load model '" << model_path
                          << "': " << candidate->error_message() << "\n";
            }
        }
        engine = std::make_unique<lapis::MCTSEngine>(*active_eval, tb.get(), cfg);
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        line = trim(line);
        if (line.empty()) {
            continue;
        }

        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;

        if (cmd == "uci") {
            std::lock_guard<std::mutex> lk(io_mtx);
            std::cout << "id name Lapis C++20\n"
                      << "id author Lapis\n"
                      << "option name ModelPath type string default \n"
                      << "option name SyzygyPath type string default \n"
                      << "option name BatchSize type spin default 8 min 1 max 15\n"
                      << "option name Cpuct type string default 1.5\n"
                      << "option name ReuseTree type check default true\n"
                      << "option name UseSyzygy type check default true\n"
                      << "uciok" << std::endl;
        } else if (cmd == "isready") {
            reload_backends();
            std::lock_guard<std::mutex> lk(io_mtx);
            std::cout << "readyok" << std::endl;
        } else if (cmd == "setoption") {
            join_worker();
            std::string tok, name, value;
            bool reading_name = false;
            bool reading_val = false;
            while (iss >> tok) {
                if (tok == "name") {
                    reading_name = true;
                    reading_val = false;
                } else if (tok == "value") {
                    reading_name = false;
                    reading_val = true;
                } else if (reading_name) {
                    if (!name.empty()) name += ' ';
                    name += tok;
                } else if (reading_val) {
                    if (!value.empty()) value += ' ';
                    value += tok;
                }
            }
            if (name == "ModelPath") {
                model_path = value;
            } else if (name == "SyzygyPath") {
                syzygy_path = value;
            } else if (name == "BatchSize") {
                cfg.batch_size = std::clamp(std::stoi(value), 1, lapis::kMaxBatchSize);
                engine->set_config(cfg);
            } else if (name == "Cpuct") {
                cfg.c_puct = std::stof(value);
                engine->set_config(cfg);
            } else if (name == "ReuseTree") {
                cfg.reuse_tree = (value == "true" || value == "1");
                engine->set_config(cfg);
            } else if (name == "UseSyzygy") {
                cfg.use_syzygy = (value == "true" || value == "1");
                engine->set_config(cfg);
            }
        } else if (cmd == "ucinewgame") {
            join_worker();
            board = chess::Board();
            rep_hashes = {board.hash()};
            engine->clear_tree();
        } else if (cmd == "position") {
            join_worker();
            std::string sub;
            iss >> sub;
            if (sub == "startpos") {
                board = chess::Board();
            } else if (sub == "fen") {
                std::string fen_part, fen;
                int fields = 0;
                while (fields < 6 && (iss >> fen_part)) {
                    if (fen_part == "moves") {
                        sub = "moves";
                        break;
                    }
                    if (!fen.empty()) fen += ' ';
                    fen += fen_part;
                    ++fields;
                }
                if (!fen.empty()) {
                    board.setFen(fen);
                }
            }
            rep_hashes = {board.hash()};

            std::string tok = (sub == "moves") ? "moves" : "";
            if (tok.empty()) {
                iss >> tok;
            }
            if (tok == "moves") {
                std::string uci_move;
                while (iss >> uci_move) {
                    const chess::Move m = chess::uci::uciToMove(board, uci_move);
                    if (m == chess::Move::NO_MOVE) {
                        break;
                    }
                    const bool irreversible =
                        (board.at<chess::PieceType>(m.from()) == chess::PieceType::PAWN) ||
                        board.isCapture(m);
                    board.makeMove(m);
                    if (irreversible) {
                        rep_hashes.clear();
                    }
                    rep_hashes.push_back(board.hash());
                }
            }
        } else if (cmd == "go") {
            join_worker();
            lapis::SearchLimits limits;
            std::string tok;
            while (iss >> tok) {
                if (tok == "nodes") {
                    iss >> limits.nodes;
                } else if (tok == "movetime") {
                    iss >> limits.movetime_ms;
                } else if (tok == "wtime") {
                    iss >> limits.wtime_ms;
                } else if (tok == "btime") {
                    iss >> limits.btime_ms;
                } else if (tok == "winc") {
                    iss >> limits.winc_ms;
                } else if (tok == "binc") {
                    iss >> limits.binc_ms;
                } else if (tok == "movestogo") {
                    iss >> limits.movestogo;
                } else if (tok == "infinite") {
                    limits.infinite = true;
                }
            }
            if (limits.nodes == 0 && limits.movetime_ms == 0 && limits.wtime_ms == 0 &&
                limits.btime_ms == 0 && !limits.infinite) {
                limits.nodes = 200;
            }

            chess::Board search_board = board;
            std::vector<std::uint64_t> search_hashes = rep_hashes;
            worker = std::thread([&, search_board, search_hashes, limits]() {
                const auto res = engine->search(
                    search_board,
                    search_hashes,
                    limits,
                    [&](const lapis::SearchInfo& info) {
                        std::lock_guard<std::mutex> lk(io_mtx);
                        print_search_info(info);
                    });
                std::lock_guard<std::mutex> lk(io_mtx);
                const std::string best = (res.best_move != chess::Move::NO_MOVE)
                                             ? chess::uci::moveToUci(res.best_move)
                                             : "0000";
                std::cout << "bestmove " << best << std::endl;
            });
        } else if (cmd == "stop") {
            join_worker();
        } else if (cmd == "quit") {
            join_worker();
            break;
        }
    }

    join_worker();
    return 0;
}
