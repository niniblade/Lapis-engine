#include "lapis/syzygy.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <tuple>
#include <utility>

#include "lapis/encoder.hpp"
#include "tb_lapis.h"

namespace lapis {

namespace {

#ifdef _WIN32
inline constexpr char kPathSep = ';';
#else
inline constexpr char kPathSep = ':';
#endif

std::mutex& syzygy_lifecycle_mutex() {
    static std::mutex mtx;
    return mtx;
}

SyzygyTablebase*& active_owner() {
    static SyzygyTablebase* owner = nullptr;
    return owner;
}

std::string trim_copy(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return std::string(sv);
}

int piece_count_from_tablename(std::string_view name) {
    int count = 0;
    for (char c : name) {
        switch (c) {
            case 'K':
            case 'Q':
            case 'R':
            case 'B':
            case 'N':
            case 'P':
                ++count;
                break;
            default:
                break;
        }
    }
    return count;
}

bool is_zeroing_move(const chess::Board& board, chess::Move move) noexcept {
    return board.isCapture(move) || board.at<chess::PieceType>(move.from()) == chess::PieceType::PAWN;
}

unsigned syzygy_ep_square(const chess::Board& board) {
    if (!has_legal_en_passant(board)) {
        return 0U;
    }
    return static_cast<unsigned>(board.enpassantSq().index());
}

}  // namespace

std::vector<std::string> split_syzygy_paths(std::string_view path_spec) {
    std::vector<std::string> out;
    std::size_t start = 0;
    while (start <= path_spec.size()) {
        const std::size_t pos = path_spec.find(kPathSep, start);
        const std::size_t len = (pos == std::string_view::npos) ? (path_spec.size() - start) : (pos - start);
        std::string part = trim_copy(path_spec.substr(start, len));
        if (!part.empty()) {
            out.push_back(std::move(part));
        }
        if (pos == std::string_view::npos) {
            break;
        }
        start = pos + 1;
    }
    return out;
}

int infer_max_pieces(const std::vector<std::string>& filenames) {
    int best = 0;
    constexpr std::string_view kSuffix = ".rtbw";
    for (const auto& name : filenames) {
        if (name.size() > kSuffix.size() &&
            name.compare(name.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0) {
            best = std::max(best, piece_count_from_tablename(
                                      std::string_view(name).substr(0, name.size() - kSuffix.size())));
        }
    }
    return best;
}

int clock_adjusted_wdl(int wdl, std::optional<int> dtz, int halfmove_clock) noexcept {
    if (wdl == kWdlDraw || wdl == kWdlCursedWin || wdl == kWdlBlessedLoss) {
        return kWdlDraw;
    }
    if (dtz.has_value() && halfmove_clock + std::abs(*dtz) > 100) {
        return kWdlDraw;
    }
    return wdl;
}

double wdl_value(int wdl) noexcept {
    if (wdl == kWdlWin) {
        return 1.0;
    }
    if (wdl == kWdlLoss) {
        return -1.0;
    }
    return 0.0;
}

bool is_probeable(const chess::Board& board, int max_pieces) noexcept {
    return max_pieces > 0 &&
           board.castlingRights().isEmpty() &&
           board.halfMoveClock() < 100U &&
           board.occ().count() <= max_pieces;
}

std::optional<RootProbeResult> choose_root_move(
    const chess::Board& board,
    const ChildWdlProbeFn& probe_wdl,
    const ChildDtzProbeFn& probe_dtz) {
    chess::Movelist legal;
    chess::movegen::legalmoves(legal, board);
    if (legal.empty()) {
        return std::nullopt;
    }

    std::vector<std::pair<std::string, chess::Move>> sorted_moves;
    sorted_moves.reserve(static_cast<std::size_t>(legal.size()));
    for (const chess::Move m : legal) {
        sorted_moves.emplace_back(chess::uci::moveToUci(m, board.chess960()), m);
    }
    std::sort(sorted_moves.begin(), sorted_moves.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    using SortKey = std::tuple<int, int, int, int>;
    bool has_best = false;
    SortKey best_key{};
    chess::Move best_move = chess::Move::NO_MOVE;
    int best_eff = 0;
    std::optional<int> best_dtz;

    RootProbeResult out;

    for (const auto& [uci, move] : sorted_moves) {
        (void)uci;
        chess::Board child = board;
        child.makeMove(move);

        const std::optional<int> raw_opt = probe_wdl(child);
        if (!raw_opt.has_value()) {
            continue;
        }
        ++out.tbhits;

        const int raw = *raw_opt;
        std::optional<int> dtz;
        if (probe_dtz) {
            dtz = probe_dtz(child);
        }

        const int eff = clock_adjusted_wdl(raw, dtz, static_cast<int>(child.halfMoveClock()));
        const int our = -eff;  // root POV: +2 win, 0 draw, -2 loss

        int category = 1;
        int sub = 0;
        int distance = 0;
        if (our > 0) {
            out.winning_moves.push_back(move);
            category = 3;
            sub = 0;
            distance = dtz.has_value() ? -std::abs(*dtz) : 0;
        } else if (our == 0) {
            out.drawing_moves.push_back(move);
            category = 2;
            sub = (raw == 0) ? 2 : (raw == -1 ? 1 : 0);
            distance = dtz.has_value() ? std::abs(*dtz) : 0;
        } else {
            out.losing_moves.push_back(move);
            category = 1;
            sub = 0;
            distance = dtz.has_value() ? std::abs(*dtz) : 0;
        }

        const int zeroing = is_zeroing_move(board, move) ? 1 : 0;
        const SortKey key(category, sub, distance, zeroing);
        if (!has_best || key > best_key) {
            has_best = true;
            best_key = key;
            best_move = move;
            best_eff = eff;
            best_dtz = dtz;
        }
    }

    if (!has_best) {
        return std::nullopt;
    }

    out.move = best_move;
    out.wdl = -best_eff;
    out.value = wdl_value(-best_eff);
    out.dtz = best_dtz.has_value() ? -(*best_dtz) : 0;
    return out;
}

SyzygyTablebase::SyzygyTablebase(std::string_view paths) {
    init(paths);
}

SyzygyTablebase::~SyzygyTablebase() {
    close();
}

SyzygyTablebase::SyzygyTablebase(SyzygyTablebase&& other) noexcept {
    std::lock_guard<std::mutex> lock(syzygy_lifecycle_mutex());
    paths_ = std::move(other.paths_);
    enabled_ = other.enabled_;
    max_pieces_ = other.max_pieces_;
    has_dtz_ = other.has_dtz_;
    reason_ = std::move(other.reason_);
    tb_hits_.store(other.tb_hits_.load(std::memory_order_relaxed), std::memory_order_relaxed);

    if (active_owner() == &other) {
        active_owner() = this;
    }
    other.enabled_ = false;
    other.max_pieces_ = 0;
    other.has_dtz_ = false;
    other.reason_ = "moved";
    other.tb_hits_.store(0, std::memory_order_relaxed);
}

SyzygyTablebase& SyzygyTablebase::operator=(SyzygyTablebase&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    close();
    std::lock_guard<std::mutex> lock(syzygy_lifecycle_mutex());
    paths_ = std::move(other.paths_);
    enabled_ = other.enabled_;
    max_pieces_ = other.max_pieces_;
    has_dtz_ = other.has_dtz_;
    reason_ = std::move(other.reason_);
    tb_hits_.store(other.tb_hits_.load(std::memory_order_relaxed), std::memory_order_relaxed);

    if (active_owner() == &other) {
        active_owner() = this;
    }
    other.enabled_ = false;
    other.max_pieces_ = 0;
    other.has_dtz_ = false;
    other.reason_ = "moved";
    other.tb_hits_.store(0, std::memory_order_relaxed);
    return *this;
}

bool SyzygyTablebase::init(std::string_view paths) {
    std::lock_guard<std::mutex> lock(syzygy_lifecycle_mutex());

    if (active_owner() == this) {
        lapis_tb_free();
        active_owner() = nullptr;
    }
    enabled_ = false;
    max_pieces_ = 0;
    has_dtz_ = false;
    reason_.clear();
    tb_hits_.store(0, std::memory_order_relaxed);
    paths_ = split_syzygy_paths(paths);

    std::vector<std::string> valid_dirs;
    bool has_any_dir = false;
    bool has_rtbw = false;

    for (const auto& dir : paths_) {
        std::error_code ec;
        if (!std::filesystem::is_directory(dir, ec) || ec) {
            continue;
        }
        has_any_dir = true;
        bool dir_has_rtbw = false;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (ec) {
                break;
            }
            if (!entry.is_regular_file(ec) || ec) {
                continue;
            }
            if (entry.path().extension() == ".rtbw") {
                dir_has_rtbw = true;
                has_rtbw = true;
                break;
            }
        }
        if (dir_has_rtbw) {
            valid_dirs.push_back(dir);
        } else {
            // Keep existing directories in case DTZ-only or auxiliary directory is paired.
            valid_dirs.push_back(dir);
        }
    }

    if (!has_any_dir) {
        reason_ = "no Syzygy directory configured";
        return false;
    }
    if (!has_rtbw) {
        reason_ = "no .rtbw files found";
        return false;
    }

    std::string joined;
    for (std::size_t i = 0; i < valid_dirs.size(); ++i) {
        if (i > 0) {
            joined.push_back(kPathSep);
        }
        joined += valid_dirs[i];
    }

    if (!lapis_tb_init(joined.c_str())) {
        reason_ = "tb_init failed";
        return false;
    }

    const int max_p = static_cast<int>(lapis_tb_max_pieces());
    if (max_p <= 0) {
        lapis_tb_free();
        reason_ = "no valid Syzygy tables loaded";
        return false;
    }

    active_owner() = this;
    enabled_ = true;
    max_pieces_ = max_p;
    has_dtz_ = lapis_tb_has_dtz();
    return true;
}

void SyzygyTablebase::close() noexcept {
    std::lock_guard<std::mutex> lock(syzygy_lifecycle_mutex());
    if (active_owner() == this) {
        lapis_tb_free();
        active_owner() = nullptr;
    }
    enabled_ = false;
    max_pieces_ = 0;
    has_dtz_ = false;
    reason_ = "closed";
}

std::optional<int> SyzygyTablebase::probe_wdl_raw(const chess::Board& board) const {
    if (!enabled_ || max_pieces_ <= 0 || !board.castlingRights().isEmpty() ||
        board.occ().count() > max_pieces_ ||
        board.pieces(chess::PieceType::KING, chess::Color::WHITE).count() != 1 ||
        board.pieces(chess::PieceType::KING, chess::Color::BLACK).count() != 1) {
        return std::nullopt;
    }
    int wdl = 0;
    const bool ok = lapis_tb_probe_wdl(
        board.us(chess::Color::WHITE).getBits(),
        board.us(chess::Color::BLACK).getBits(),
        board.pieces(chess::PieceType::KING).getBits(),
        board.pieces(chess::PieceType::QUEEN).getBits(),
        board.pieces(chess::PieceType::ROOK).getBits(),
        board.pieces(chess::PieceType::BISHOP).getBits(),
        board.pieces(chess::PieceType::KNIGHT).getBits(),
        board.pieces(chess::PieceType::PAWN).getBits(),
        syzygy_ep_square(board),
        board.sideToMove() == chess::Color::WHITE,
        &wdl);
    if (!ok) {
        return std::nullopt;
    }
    return wdl;
}

std::optional<int> SyzygyTablebase::probe_dtz_raw(const chess::Board& board) const {
    if (!enabled_ || !has_dtz_ || max_pieces_ <= 0 || !board.castlingRights().isEmpty() ||
        board.occ().count() > max_pieces_ ||
        board.pieces(chess::PieceType::KING, chess::Color::WHITE).count() != 1 ||
        board.pieces(chess::PieceType::KING, chess::Color::BLACK).count() != 1) {
        return std::nullopt;
    }
    int dtz = 0;
    const bool ok = lapis_tb_probe_dtz(
        board.us(chess::Color::WHITE).getBits(),
        board.us(chess::Color::BLACK).getBits(),
        board.pieces(chess::PieceType::KING).getBits(),
        board.pieces(chess::PieceType::QUEEN).getBits(),
        board.pieces(chess::PieceType::ROOK).getBits(),
        board.pieces(chess::PieceType::BISHOP).getBits(),
        board.pieces(chess::PieceType::KNIGHT).getBits(),
        board.pieces(chess::PieceType::PAWN).getBits(),
        syzygy_ep_square(board),
        board.sideToMove() == chess::Color::WHITE,
        &dtz);
    if (!ok) {
        return std::nullopt;
    }
    return dtz;
}

std::optional<double> SyzygyTablebase::probe_wdl_value(const chess::Board& board) const {
    if (!enabled_ || !is_probeable(board, max_pieces_)) {
        return std::nullopt;
    }
    const std::optional<int> raw = probe_wdl_raw(board);
    if (!raw.has_value()) {
        return std::nullopt;
    }
    const std::optional<int> dtz = has_dtz_ ? probe_dtz_raw(board) : std::nullopt;
    tb_hits_.fetch_add(1, std::memory_order_relaxed);
    return wdl_value(clock_adjusted_wdl(*raw, dtz, static_cast<int>(board.halfMoveClock())));
}

std::optional<RootProbeResult> SyzygyTablebase::probe_root(const chess::Board& board) const {
    if (!enabled_ || !is_probeable(board, max_pieces_)) {
        return std::nullopt;
    }
    auto res = choose_root_move(
        board,
        [this](const chess::Board& child) { return probe_wdl_raw(child); },
        has_dtz_ ? ChildDtzProbeFn([this](const chess::Board& child) { return probe_dtz_raw(child); })
                 : ChildDtzProbeFn{});
    if (res.has_value()) {
        tb_hits_.fetch_add(static_cast<std::uint64_t>(res->tbhits), std::memory_order_relaxed);
    }
    return res;
}

}  // namespace lapis
