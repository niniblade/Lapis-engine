#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include <chess.hpp>

namespace lapis {

inline constexpr int kPlanes = 18;
inline constexpr int kSquares = 64;
inline constexpr int kInputSize = kPlanes * kSquares;  // 1152
inline constexpr int kBaseMoves = 4096;
inline constexpr int kUnderpromoMoves = 66;
inline constexpr int kNumActions = kBaseMoves + kUnderpromoMoves;  // 4162
inline constexpr int kNumMoves = kNumActions;

/** Map square 0..63 to canonical side-to-move orientation (own inverse). */
[[nodiscard]] constexpr int canonical_square(int sq, chess::Color turn) noexcept {
    return (turn == chess::Color::WHITE) ? sq : (sq ^ 56);
}

/** Return true iff the board has at least one legal en-passant capture. */
[[nodiscard]] bool has_legal_en_passant(const chess::Board& board);

/** Encode board as raw (18, 8, 8) uint8 planes (halfmove clock unscaled in [0, 100]). */
void encode_board_u8(const chess::Board& board, std::uint8_t* out_18x8x8);

/** Encode board as float32 (18, 8, 8) planes matching chessbot.encoding.encode_input(). */
void encode_board(const chess::Board& board, float* out_18x8x8);

/** Map a move played by `turn` to its canonical action index in [0, 4161], or -1 if invalid. */
[[nodiscard]] int move_to_action_index(chess::Color turn, chess::Move move) noexcept;

/** Map a move on `board` to its canonical action index in [0, 4161], or -1 if invalid. */
[[nodiscard]] int move_to_action_index(const chess::Board& board, chess::Move move) noexcept;

/** Reconstruct a chess::Move on `board` from an action index in [0, 4161]. */
[[nodiscard]] chess::Move action_index_to_move(const chess::Board& board, int idx) noexcept;

/** Return all legal (action_index, move) pairs sorted ascending by action index. */
[[nodiscard]] std::vector<std::pair<int, chess::Move>> legal_actions(const chess::Board& board);

/** Return sorted ascending legal action indices in [0, 4161] for `board`. */
[[nodiscard]] std::vector<int> legal_action_indices(const chess::Board& board);

}  // namespace lapis
