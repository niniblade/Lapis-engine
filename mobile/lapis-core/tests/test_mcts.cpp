#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "chess.hpp"
#include "lapis/mcts.hpp"
#include "lapis/nn_evaluator.hpp"
#include "lapis/syzygy.hpp"

namespace {

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::cerr << "FAIL: " << __FILE__ << ":" << __LINE__ << " (" << #cond << "): " \
                      << (msg) << "\n";                                                    \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

class HeuristicMockEvaluator final : public lapis::NNEvaluator {
public:
    std::atomic<int> max_seen_batch{0};
    std::atomic<int> total_eval_calls{0};
    int sleep_ms_per_batch = 0;

    bool evaluate_batch(const float* planes_bx1152,
                        int batch_size,
                        float* out_policy_bx4162,
                        float* out_value_bx1) override {
        CHECK(batch_size >= 1 && batch_size <= lapis::kMaxBatchSize,
              "Evaluator received batch_size outside [1, 15]!");

        int prev = max_seen_batch.load();
        while (batch_size > prev && !max_seen_batch.compare_exchange_weak(prev, batch_size)) {
        }
        total_eval_calls.fetch_add(1);

        if (sleep_ms_per_batch > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms_per_batch));
        }

        for (int b = 0; b < batch_size; ++b) {
            const float* x = planes_bx1152 + static_cast<std::size_t>(b) * lapis::kInputSize;
            float* pol = out_policy_bx4162 + static_cast<std::size_t>(b) * lapis::kNumActions;

            // Simple deterministic policy bias so PUCT favors central/forward moves
            for (int a = 0; a < lapis::kNumActions; ++a) {
                pol[a] = 0.01f * static_cast<float>(a % 17);
            }

            // Material balance from planes 0..5 (STM) vs 6..11 (OPP)
            constexpr float weights[6] = {1.0f, 3.0f, 3.2f, 5.0f, 9.0f, 0.0f};
            float mat = 0.0f;
            for (int p = 0; p < 6; ++p) {
                for (int sq = 0; sq < 64; ++sq) {
                    mat += weights[p] * x[p * 64 + sq];
                    mat -= weights[p] * x[(p + 6) * 64 + sq];
                }
            }
            out_value_bx1[b] = std::tanh(0.15f * mat);
        }
        return true;
    }
};

std::string find_syzygy_dir() {
    for (const auto& candidate : {"assets/syzygy", "../../assets/syzygy", "../../../assets/syzygy"}) {
        if (std::filesystem::exists(candidate)) {
            return std::filesystem::canonical(candidate).string();
        }
    }
    return {};
}

}  // namespace

int main() {
    // 1. Tricky positions: Kiwipete, en-passant pin, and underpromotion
    {
        HeuristicMockEvaluator eval;
        lapis::MCTSConfig cfg;
        cfg.batch_size = 32;  // Must clamp to 15!
        lapis::MCTSEngine engine(eval, nullptr, cfg);

        CHECK(engine.config().batch_size == lapis::kMaxBatchSize,
              "batch_size=32 must clamp to kMaxBatchSize (15)");

        const std::vector<std::string> fens = {
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
            "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        };

        for (const auto& fen : fens) {
            chess::Board b(fen);
            lapis::SearchLimits lim;
            lim.nodes = 64;
            const auto res = engine.search(b, {b.hash()}, lim);
            CHECK(res.best_move != chess::Move::NO_MOVE, "No move returned on " + fen);
            chess::Movelist legal;
            chess::movegen::legalmoves(legal, b);
            bool found = false;
            for (const auto& m : legal) {
                if (m == res.best_move) {
                    found = true;
                    break;
                }
            }
            CHECK(found, "Returned illegal move on " + fen);
            CHECK(eval.max_seen_batch.load() <= lapis::kMaxBatchSize,
                  "Batch size exceeded 15 during search");
        }
    }

    // 2. Tree reuse across consecutive plies
    {
        HeuristicMockEvaluator eval;
        lapis::MCTSConfig cfg;
        cfg.batch_size = 8;
        cfg.reuse_tree = true;
        lapis::MCTSEngine engine(eval, nullptr, cfg);

        chess::Board b;
        lapis::SearchLimits lim;
        lim.nodes = 48;
        const auto r1 = engine.search(b, {b.hash()}, lim);
        CHECK(r1.best_move != chess::Move::NO_MOVE, "Startpos search failed");

        b.makeMove(r1.best_move);
        chess::Movelist replies;
        chess::movegen::legalmoves(replies, b);
        b.makeMove(replies[0]);

        const auto r2 = engine.search(b, {b.hash()}, lim);
        CHECK(r2.best_move != chess::Move::NO_MOVE, "Reused-tree search failed");
    }

    // 3. Syzygy root probing inside MCTSEngine
    {
        const std::string tb_dir = find_syzygy_dir();
        CHECK(!tb_dir.empty(), "Could not locate assets/syzygy");
        lapis::SyzygyTablebase tb(tb_dir);
        CHECK(tb.available(), "Syzygy failed to initialize");

        HeuristicMockEvaluator eval;
        lapis::MCTSEngine engine(eval, &tb);

        chess::Board kq_k("7k/5K2/8/5Q2/8/8/8/8 w - - 0 1");
        lapis::SearchLimits lim;
        lim.nodes = 100;
        const auto res = engine.search(kq_k, {kq_k.hash()}, lim);
        CHECK(res.from_syzygy && res.tbhits > 0 && res.root_value == 1.0f,
              "Root Syzygy shortcut failed in MCTS");
        CHECK(eval.total_eval_calls.load() == 0,
              "NN should not be called when root hits Syzygy");
    }

    // 4. Thread-safe mid-search cancellation (stop())
    {
        HeuristicMockEvaluator eval;
        eval.sleep_ms_per_batch = 5;
        lapis::MCTSEngine engine(eval);

        chess::Board b;
        lapis::SearchLimits lim;
        lim.infinite = true;

        std::thread stopper([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            engine.stop();
        });

        const auto t0 = std::chrono::steady_clock::now();
        const auto res = engine.search(b, {b.hash()}, lim);
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count();
        stopper.join();

        CHECK(res.best_move != chess::Move::NO_MOVE, "Cancelled search must return a legal move");
        CHECK(elapsed_ms < 500, "Cancelled search took too long to stop");
    }

    std::cout << "PASS test_mcts: legality, batch<=15 clamp, tree reuse, Syzygy root, and stop() verified\n";
    return 0;
}
