#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <chess.hpp>

#include "lapis/encoder.hpp"
#include "parity_fixture.hpp"

namespace {

#ifndef LAPIS_DEFAULT_PARITY_FIXTURE
#define LAPIS_DEFAULT_PARITY_FIXTURE "mobile/fixtures/parity_100.bin"
#endif

void fail(const std::string& msg) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
}

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::ostringstream oss_;                                               \
            oss_ << __FILE__ << ":" << __LINE__ << " (" << #cond << "): " << msg; \
            fail(oss_.str());                                                      \
        }                                                                          \
    } while (false)

std::uint32_t float_bits(float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

std::string resolve_fixture_path(int argc, char** argv) {
    if (argc > 1 && argv[1] && argv[1][0] != '\0') {
        return argv[1];
    }
    std::vector<std::string> candidates = {
        LAPIS_DEFAULT_PARITY_FIXTURE,
        "mobile/fixtures/parity_100.bin",
        "../fixtures/parity_100.bin",
        "../../mobile/fixtures/parity_100.bin",
    };
    for (const auto& c : candidates) {
        if (std::filesystem::is_regular_file(c)) {
            return c;
        }
    }
    return LAPIS_DEFAULT_PARITY_FIXTURE;
}

void test_exhaustive_underpromotions_and_special_moves() {
    // Exhaustively check all 66 underpromotion indices (files a..h, df in -1..1, N/B/R)
    // for both White and Black.
    std::set<int> seen_white;
    std::set<int> seen_black;
    const std::array<chess::PieceType, 3> promos = {
        chess::PieceType::KNIGHT,
        chess::PieceType::BISHOP,
        chess::PieceType::ROOK,
    };

    int expected_idx = lapis::kBaseMoves;
    for (int f = 0; f < 8; ++f) {
        for (int df = -1; df <= 1; ++df) {
            const int tf = f + df;
            if (tf < 0 || tf >= 8) continue;
            for (const auto promo : promos) {
                // White pawn on rank 7 -> rank 8
                {
                    const auto from = chess::Square(chess::File(f), chess::Rank::RANK_7);
                    const auto to = chess::Square(chess::File(tf), chess::Rank::RANK_8);
                    const auto mv = chess::Move::make<chess::Move::PROMOTION>(from, to, promo);
                    const int idx = lapis::move_to_action_index(chess::Color::WHITE, mv);
                    CHECK(idx == expected_idx, "white underpromo index order mismatch");
                    seen_white.insert(idx);

                    chess::Board b("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
                    const chess::Move rt = lapis::action_index_to_move(b, idx);
                    CHECK(rt == mv, "white underpromo roundtrip mismatch");
                }
                // Black pawn on rank 2 -> rank 1
                {
                    const auto from = chess::Square(chess::File(f), chess::Rank::RANK_2);
                    const auto to = chess::Square(chess::File(tf), chess::Rank::RANK_1);
                    const auto mv = chess::Move::make<chess::Move::PROMOTION>(from, to, promo);
                    const int idx = lapis::move_to_action_index(chess::Color::BLACK, mv);
                    CHECK(idx == expected_idx, "black underpromo index order mismatch");
                    seen_black.insert(idx);

                    chess::Board b("4k3/8/8/8/8/8/8/4K3 b - - 0 1");
                    const chess::Move rt = lapis::action_index_to_move(b, idx);
                    CHECK(rt == mv, "black underpromo roundtrip mismatch");
                }
                ++expected_idx;
            }
        }
    }
    CHECK(expected_idx == lapis::kNumActions, "expected exactly 66 underpromotions");
    CHECK(static_cast<int>(seen_white.size()) == lapis::kUnderpromoMoves, "duplicate white underpromo");
    CHECK(static_cast<int>(seen_black.size()) == lapis::kUnderpromoMoves, "duplicate black underpromo");

    // Verify all 4 castling moves (white/black kingside/queenside) map to king destination
    // squares and round-trip back to Move::CASTLING with rook target.
    {
        chess::Board bw("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
        const auto oo = chess::uci::uciToMove(bw, "e1g1");
        const auto ooo = chess::uci::uciToMove(bw, "e1c1");
        CHECK(oo.typeOf() == chess::Move::CASTLING && ooo.typeOf() == chess::Move::CASTLING,
              "expected castling moves");
        const int idx_oo = lapis::move_to_action_index(bw, oo);
        const int idx_ooo = lapis::move_to_action_index(bw, ooo);
        CHECK(idx_oo == 4 * 64 + 6, "white O-O index mismatch");
        CHECK(idx_ooo == 4 * 64 + 2, "white O-O-O index mismatch");
        CHECK(lapis::action_index_to_move(bw, idx_oo) == oo, "white O-O roundtrip mismatch");
        CHECK(lapis::action_index_to_move(bw, idx_ooo) == ooo, "white O-O-O roundtrip mismatch");

        chess::Board bb("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1");
        const auto boo = chess::uci::uciToMove(bb, "e8g8");
        const auto booo = chess::uci::uciToMove(bb, "e8c8");
        const int idx_boo = lapis::move_to_action_index(bb, boo);
        const int idx_booo = lapis::move_to_action_index(bb, booo);
        CHECK(idx_boo == idx_oo && idx_booo == idx_ooo, "black/white castling symmetry mismatch");
        CHECK(lapis::action_index_to_move(bb, idx_boo) == boo, "black O-O roundtrip mismatch");
        CHECK(lapis::action_index_to_move(bb, idx_booo) == booo, "black O-O-O roundtrip mismatch");
    }

    // Halfmove clamping above 100
    {
        chess::Board hm("4k3/8/8/8/8/8/8/4K3 w - - 150 1");
        std::array<std::uint8_t, lapis::kInputSize> u8{};
        std::array<float, lapis::kInputSize> f32{};
        lapis::encode_board_u8(hm, u8.data());
        lapis::encode_board(hm, f32.data());
        for (int sq = 0; sq < lapis::kSquares; ++sq) {
            CHECK(u8[17 * lapis::kSquares + sq] == 100, "halfmove u8 clamp mismatch");
            CHECK(f32[17 * lapis::kSquares + sq] == 1.0f, "halfmove f32 clamp mismatch");
        }
    }

    // Out-of-bounds action index safely returns NO_MOVE
    {
        chess::Board b;
        CHECK(lapis::action_index_to_move(b, -1) == chess::Move::NO_MOVE, "negative index");
        CHECK(lapis::action_index_to_move(b, lapis::kNumActions) == chess::Move::NO_MOVE,
              "out-of-range index");
    }
}

}  // namespace

int main(int argc, char** argv) {
    test_exhaustive_underpromotions_and_special_moves();

    const std::string path = resolve_fixture_path(argc, argv);
    const auto rows = lapis::test_fixture::load_parity_fixture(path);
    CHECK(rows.size() == 100, "expected 100 rows in parity_100.bin");

    std::map<std::string, std::size_t> by_id;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        by_id[rows[i].id] = i;
    }

    double global_max_abs_diff = 0.0;
    std::size_t mirror_pairs_checked = 0;
    std::size_t exact_movelist_rows = 0;
    std::size_t backrank_pawn_delta_rows = 0;

    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        chess::Board board(row.fen);

        const bool actual_turn = (board.sideToMove() == chess::Color::WHITE);
        CHECK(actual_turn == row.turn, "turn mismatch on " + row.id);
        CHECK(static_cast<int>(board.halfMoveClock()) == row.halfmove,
              "halfmove mismatch on " + row.id);

        // 1. Check raw uint8 planes
        std::array<std::uint8_t, lapis::kInputSize> actual_u8{};
        lapis::encode_board_u8(board, actual_u8.data());
        for (int k = 0; k < lapis::kInputSize; ++k) {
            CHECK(actual_u8[static_cast<std::size_t>(k)] == row.x_u8[static_cast<std::size_t>(k)],
                  "x_u8 mismatch on " + row.id + " at plane=" + std::to_string(k / 64) +
                      " sq=" + std::to_string(k % 64));
        }

        // 2. Check bit-exact float32 planes (0.0f max abs diff + exact IEEE-754 bits)
        std::array<float, lapis::kInputSize> actual_f32{};
        lapis::encode_board(board, actual_f32.data());
        for (int k = 0; k < lapis::kInputSize; ++k) {
            const float a = actual_f32[static_cast<std::size_t>(k)];
            const float e = row.x_f32[static_cast<std::size_t>(k)];
            const double diff = std::abs(static_cast<double>(a) - static_cast<double>(e));
            if (diff > global_max_abs_diff) {
                global_max_abs_diff = diff;
            }
            CHECK(float_bits(a) == float_bits(e) && diff == 0.0,
                  "x_f32 bit mismatch on " + row.id + " at plane=" + std::to_string(k / 64) +
                      " sq=" + std::to_string(k % 64));
        }

        // 3. Check legal action indices and round-trip legality
        chess::Movelist generated_legal;
        chess::movegen::legalmoves(generated_legal, board);
        std::set<std::uint16_t> legal_move_bits;
        for (const auto m : generated_legal) {
            legal_move_bits.insert(m.move());
        }

        const std::vector<int> actual_indices = lapis::legal_action_indices(board);
        const bool has_backrank_pawn =
            !(board.pieces(chess::PieceType::PAWN) &
              (chess::Bitboard(chess::Rank::RANK_1) | chess::Bitboard(chess::Rank::RANK_8)))
                 .empty();

        // Verify uniqueness, bounds, and round-trip legality for all C++ legal moves
        for (std::size_t j = 0; j < actual_indices.size(); ++j) {
            const int idx = actual_indices[j];
            CHECK(idx >= 0 && idx < lapis::kNumActions, "action index out of range on " + row.id);
            if (j > 0) {
                CHECK(actual_indices[j - 1] < idx, "duplicate/unsorted action index on " + row.id);
            }
            const chess::Move rt = lapis::action_index_to_move(board, idx);
            CHECK(legal_move_bits.count(rt.move()) == 1,
                  "action_index_to_move not in legalmoves on " + row.id);
            if (board.at<chess::PieceType>(rt.to()) != chess::PieceType::KING ||
                rt.typeOf() == chess::Move::CASTLING) {
                CHECK(board.isLegal(rt), "action_index_to_move failed isLegal on " + row.id);
            }
            CHECK(lapis::move_to_action_index(board, rt) == idx,
                  "round-trip action_index_to_move -> move_to_action_index failed on " + row.id);
        }

        if (!has_backrank_pawn) {
            CHECK(actual_indices == row.indices, "legal_action_indices mismatch on " + row.id);
            CHECK(actual_indices.size() == row.legal.size(),
                  "legal move count mismatch on " + row.id);

            std::vector<int> uci_indices;
            uci_indices.reserve(row.legal.size());
            for (const std::string& uci_str : row.legal) {
                const chess::Move m = chess::uci::uciToMove(board, uci_str);
                CHECK(m != chess::Move::NO_MOVE && legal_move_bits.count(m.move()) == 1,
                      "uciToMove invalid/illegal for '" + uci_str + "' on " + row.id);
                const int idx = lapis::move_to_action_index(board, m);
                CHECK(idx >= 0 && idx < lapis::kNumActions, "invalid index for " + uci_str);
                const chess::Move rt = lapis::action_index_to_move(board, idx);
                CHECK(rt == m, "round-trip Move mismatch for " + uci_str + " on " + row.id);
                CHECK(chess::uci::moveToUci(rt) == uci_str,
                      "round-trip UCI mismatch for " + uci_str + " on " + row.id);
                uci_indices.push_back(idx);
            }
            std::sort(uci_indices.begin(), uci_indices.end());
            CHECK(uci_indices == row.indices, "UCI->index set mismatch on " + row.id);
            ++exact_movelist_rows;
        } else {
            // Invalid FENs with pawns on rank 1 (syzygy/10..12 in parity_100.bin):
            // python-chess permits a double pawn push from rank 1 -> rank 3, whereas FIDE rules /
            // chess-library only allow double pushes from rank 2. Verify that is the sole delta.
            std::vector<int> filtered_expected_indices;
            for (const std::string& uci_str : row.legal) {
                const chess::Move m = chess::uci::uciToMove(board, uci_str);
                const bool is_rank1_double_push =
                    m.from().rank() == chess::Rank::RANK_1 &&
                    m.to().rank() == chess::Rank::RANK_3 &&
                    board.at<chess::PieceType>(m.from()) == chess::PieceType::PAWN;
                if (is_rank1_double_push) {
                    continue;
                }
                CHECK(m != chess::Move::NO_MOVE && legal_move_bits.count(m.move()) == 1,
                      "unexpected non-rank1-double-push diff '" + uci_str + "' on " + row.id);
                filtered_expected_indices.push_back(lapis::move_to_action_index(board, m));
            }
            std::sort(filtered_expected_indices.begin(), filtered_expected_indices.end());
            CHECK(actual_indices == filtered_expected_indices,
                  "filtered legal_action_indices mismatch on backrank-pawn row " + row.id);
            ++backrank_pawn_delta_rows;
        }

        // 5. Verify legal argmax matches golden top1 / top1_index
        if (actual_indices.empty()) {
            CHECK(row.top1_index == -1 && row.top1 == "0000", "terminal top1 mismatch on " + row.id);
        } else {
            int best_idx = -1;
            float best_logit = -std::numeric_limits<float>::infinity();
            for (const int idx : actual_indices) {
                const float logit = row.logits[static_cast<std::size_t>(idx)];
                if (best_idx < 0 || logit > best_logit) {
                    best_logit = logit;
                    best_idx = idx;
                }
            }
            CHECK(best_idx == row.top1_index, "top1_index mismatch on " + row.id);
            CHECK(chess::uci::moveToUci(lapis::action_index_to_move(board, best_idx)) == row.top1,
                  "top1 UCI mismatch on " + row.id);
        }

        // 6. Verify mirror twins match bit-for-bit
        if (row.mirror_of.has_value()) {
            const auto it = by_id.find(*row.mirror_of);
            CHECK(it != by_id.end(), "missing mirror_of target " + *row.mirror_of);
            const auto& other = rows[it->second];
            CHECK(row.turn != other.turn, "mirror twin turn should differ on " + row.id);
            CHECK(actual_u8 == other.x_u8, "mirror twin x_u8 mismatch on " + row.id);
            CHECK(actual_indices == other.indices, "mirror twin indices mismatch on " + row.id);
            for (int k = 0; k < lapis::kInputSize; ++k) {
                CHECK(float_bits(actual_f32[static_cast<std::size_t>(k)]) ==
                          float_bits(other.x_f32[static_cast<std::size_t>(k)]),
                      "mirror twin x_f32 bit mismatch on " + row.id);
            }
            ++mirror_pairs_checked;
        }
    }

    CHECK(mirror_pairs_checked == 10, "expected 10 mirror twins in parity_100.bin");
    CHECK(exact_movelist_rows + backrank_pawn_delta_rows == 100, "unexpected row count");

    std::cout << "PASS test_parity: " << rows.size() << "/" << rows.size()
              << " tensors bit-exact (max_abs_diff=" << global_max_abs_diff
              << "), exact_legal_moves=" << exact_movelist_rows << "/" << rows.size()
              << " (backrank_pawn_rank1_double_push_delta=" << backrank_pawn_delta_rows
              << "), mirror_twins=" << mirror_pairs_checked << "\n";
    return 0;
}
