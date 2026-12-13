#include "lapis/encoder.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>

namespace lapis {

namespace {

struct UnderpromoEntry {
    std::uint8_t from_canon;
    std::uint8_t to_canon;
    chess::PieceType::underlying promo;
};

constexpr std::array<UnderpromoEntry, kUnderpromoMoves> make_underpromo_table() {
    std::array<UnderpromoEntry, kUnderpromoMoves> table{};
    std::size_t idx = 0;
    constexpr std::array<chess::PieceType::underlying, 3> promos = {
        chess::PieceType::KNIGHT,
        chess::PieceType::BISHOP,
        chess::PieceType::ROOK,
    };
    for (int f = 0; f < 8; ++f) {
        for (int df = -1; df <= 1; ++df) {
            const int tf = f + df;
            if (tf < 0 || tf >= 8) {
                continue;
            }
            for (const auto piece : promos) {
                table[idx++] = UnderpromoEntry{
                    static_cast<std::uint8_t>(6 * 8 + f),
                    static_cast<std::uint8_t>(7 * 8 + tf),
                    piece,
                };
            }
        }
    }
    return table;
}

inline constexpr auto kUnderpromoTable = make_underpromo_table();

constexpr int promo_slot(chess::PieceType::underlying pt) noexcept {
    switch (pt) {
        case chess::PieceType::KNIGHT:
            return 0;
        case chess::PieceType::BISHOP:
            return 1;
        case chess::PieceType::ROOK:
            return 2;
        default:
            return -1;
    }
}

using UnderpromoLookup = std::array<std::array<std::array<int, 3>, 8>, 8>;

constexpr UnderpromoLookup make_underpromo_lookup() {
    UnderpromoLookup lookup{};
    for (auto& rank_from : lookup) {
        for (auto& rank_to : rank_from) {
            rank_to.fill(-1);
        }
    }
    for (int i = 0; i < kUnderpromoMoves; ++i) {
        const auto& e = kUnderpromoTable[static_cast<std::size_t>(i)];
        const int f = e.from_canon & 7;
        const int tf = e.to_canon & 7;
        const int slot = promo_slot(e.promo);
        lookup[f][tf][slot] = kBaseMoves + i;
    }
    return lookup;
}

inline constexpr UnderpromoLookup kUnderpromoLookup = make_underpromo_lookup();

}  // namespace

bool has_legal_en_passant(const chess::Board& board) {
    if (board.enpassantSq() == chess::Square::NO_SQ) {
        return false;
    }
    chess::Movelist moves;
    chess::movegen::legalmoves<chess::movegen::MoveGenType::CAPTURE>(
        moves, board, chess::PieceGenType::PAWN);
    for (const chess::Move move : moves) {
        if (move.typeOf() == chess::Move::ENPASSANT) {
            return true;
        }
    }
    return false;
}

void encode_board_u8(const chess::Board& board, std::uint8_t* out_18x8x8) {
    if (!out_18x8x8) {
        return;
    }
    std::fill_n(out_18x8x8, kInputSize, std::uint8_t{0});

    const chess::Color me = board.sideToMove();
    const chess::Color opp = ~me;

    for (int pt_idx = 0; pt_idx < 6; ++pt_idx) {
        const auto pt = static_cast<chess::PieceType::underlying>(pt_idx);

        chess::Bitboard own_bb = board.pieces(pt, me);
        while (own_bb) {
            const int sq = own_bb.pop();
            out_18x8x8[pt_idx * kSquares + canonical_square(sq, me)] = 1;
        }

        chess::Bitboard opp_bb = board.pieces(pt, opp);
        while (opp_bb) {
            const int sq = opp_bb.pop();
            out_18x8x8[(6 + pt_idx) * kSquares + canonical_square(sq, me)] = 1;
        }
    }

    const auto cr = board.castlingRights();
    auto fill_plane = [out_18x8x8](int plane, std::uint8_t value) {
        if (value != 0) {
            std::fill_n(out_18x8x8 + plane * kSquares, kSquares, value);
        }
    };
    fill_plane(12, cr.has(me, chess::Board::CastlingRights::Side::KING_SIDE) ? 1 : 0);
    fill_plane(13, cr.has(me, chess::Board::CastlingRights::Side::QUEEN_SIDE) ? 1 : 0);
    fill_plane(14, cr.has(opp, chess::Board::CastlingRights::Side::KING_SIDE) ? 1 : 0);
    fill_plane(15, cr.has(opp, chess::Board::CastlingRights::Side::QUEEN_SIDE) ? 1 : 0);

    if (has_legal_en_passant(board)) {
        const int s = canonical_square(board.enpassantSq().index(), me);
        out_18x8x8[16 * kSquares + s] = 1;
    }

    const auto hm = static_cast<std::uint8_t>(std::min<std::uint32_t>(board.halfMoveClock(), 100U));
    fill_plane(17, hm);
}

void encode_board(const chess::Board& board, float* out_18x8x8) {
    if (!out_18x8x8) {
        return;
    }
    std::array<std::uint8_t, kInputSize> raw{};
    encode_board_u8(board, raw.data());

    constexpr int kBinaryElements = 17 * kSquares;
    for (int i = 0; i < kBinaryElements; ++i) {
        out_18x8x8[i] = static_cast<float>(raw[static_cast<std::size_t>(i)]);
    }
    const float hm_scaled = static_cast<float>(raw[17 * kSquares]) / 100.0f;
    std::fill_n(out_18x8x8 + 17 * kSquares, kSquares, hm_scaled);
}

int move_to_action_index(chess::Color turn, chess::Move move) noexcept {
    if (move == chess::Move::NO_MOVE || move == chess::Move::NULL_MOVE) {
        return -1;
    }
    const int from_sq = move.from().index();
    int to_sq = move.to().index();

    if (move.typeOf() == chess::Move::CASTLING) {
        // chess-library encodes castling destination as the rook square;
        // policy actions expect the king destination square (g/c file).
        const chess::File king_to_file =
            (to_sq > from_sq) ? chess::File::FILE_G : chess::File::FILE_C;
        to_sq = chess::Square(king_to_file, move.from().rank()).index();
    }

    const int f = canonical_square(from_sq, turn);
    const int t = canonical_square(to_sq, turn);

    if (move.typeOf() == chess::Move::PROMOTION) {
        const chess::PieceType promo = move.promotionType();
        if (promo != chess::PieceType::QUEEN) {
            if ((f >> 3) != 6 || (t >> 3) != 7) {
                return -1;
            }
            const int slot = promo_slot(promo.internal());
            if (slot < 0) {
                return -1;
            }
            return kUnderpromoLookup[f & 7][t & 7][slot];
        }
    }

    return f * kSquares + t;
}

int move_to_action_index(const chess::Board& board, chess::Move move) noexcept {
    return move_to_action_index(board.sideToMove(), move);
}

chess::Move action_index_to_move(const chess::Board& board, int idx) noexcept {
    if (idx < 0 || idx >= kNumActions) {
        return chess::Move::NO_MOVE;
    }

    const chess::Color turn = board.sideToMove();
    if (idx >= kBaseMoves) {
        const auto& e = kUnderpromoTable[static_cast<std::size_t>(idx - kBaseMoves)];
        const chess::Square from(canonical_square(e.from_canon, turn));
        const chess::Square to(canonical_square(e.to_canon, turn));
        return chess::Move::make<chess::Move::PROMOTION>(from, to, e.promo);
    }

    const int canon_from = idx / kSquares;
    const int canon_to = idx % kSquares;
    const chess::Square from(canonical_square(canon_from, turn));
    const chess::Square to(canonical_square(canon_to, turn));
    const chess::PieceType pt = board.at<chess::PieceType>(from);

    if (pt == chess::PieceType::KING && !board.chess960() &&
        from.rank() == to.rank() &&
        std::abs(static_cast<int>(to.file()) - static_cast<int>(from.file())) == 2) {
        const chess::File rook_file = (to > from) ? chess::File::FILE_H : chess::File::FILE_A;
        return chess::Move::make<chess::Move::CASTLING>(from, chess::Square(rook_file, from.rank()));
    }

    if (pt == chess::PieceType::PAWN) {
        if (to.rank() == chess::Rank::RANK_1 || to.rank() == chess::Rank::RANK_8) {
            return chess::Move::make<chess::Move::PROMOTION>(from, to, chess::PieceType::QUEEN);
        }
        if (to == board.enpassantSq()) {
            return chess::Move::make<chess::Move::ENPASSANT>(from, to);
        }
    }

    return chess::Move::make<chess::Move::NORMAL>(from, to);
}

std::vector<std::pair<int, chess::Move>> legal_actions(const chess::Board& board) {
    chess::Movelist moves;
    chess::movegen::legalmoves(moves, board);

    std::vector<std::pair<int, chess::Move>> out;
    out.reserve(static_cast<std::size_t>(moves.size()));
    for (const chess::Move move : moves) {
        out.emplace_back(move_to_action_index(board, move), move);
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    return out;
}

std::vector<int> legal_action_indices(const chess::Board& board) {
    chess::Movelist moves;
    chess::movegen::legalmoves(moves, board);

    std::vector<int> out;
    out.reserve(static_cast<std::size_t>(moves.size()));
    for (const chess::Move move : moves) {
        out.push_back(move_to_action_index(board, move));
    }
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace lapis
