#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <chess.hpp>

namespace lapis {

inline constexpr int kWdlWin = 2;
inline constexpr int kWdlCursedWin = 1;
inline constexpr int kWdlDraw = 0;
inline constexpr int kWdlBlessedLoss = -1;
inline constexpr int kWdlLoss = -2;

/** Normalize a path specification (e.g. colon/semicolon-separated directories). */
[[nodiscard]] std::vector<std::string> split_syzygy_paths(std::string_view path_spec);

/** Infer largest piece count from a list of `.rtbw` filenames (0 if none). */
[[nodiscard]] int infer_max_pieces(const std::vector<std::string>& filenames);

/**
 * Adjust raw tablebase WDL (-2..+2) for the 50-move rule from side-to-move POV.
 * Cursed wins (+1), blessed losses (-1), and lines exceeding clock 100 become 0.
 */
[[nodiscard]] int clock_adjusted_wdl(int wdl, std::optional<int> dtz, int halfmove_clock) noexcept;

/** Map clock-adjusted WDL (+2/0/-2) to normalized value (+1.0/0.0/-1.0). */
[[nodiscard]] double wdl_value(int wdl) noexcept;

/** Return true iff `board` is eligible for Syzygy probing (no castling, clock < 100, <= max_pieces). */
[[nodiscard]] bool is_probeable(const chess::Board& board, int max_pieces) noexcept;

struct RootProbeResult {
    chess::Move move = chess::Move::NO_MOVE;
    double value = 0.0;                  // +1.0, 0.0, or -1.0 from root POV
    int wdl = 0;                         // clock-adjusted root WDL: +2, 0, -2
    int dtz = 0;                         // signed DTZ from root POV (0 if unavailable/draw)
    int tbhits = 0;                      // number of successful child probes (> 0)
    std::vector<chess::Move> winning_moves;
    std::vector<chess::Move> drawing_moves;
    std::vector<chess::Move> losing_moves;
};

using ChildWdlProbeFn = std::function<std::optional<int>(const chess::Board&)>;
using ChildDtzProbeFn = std::function<std::optional<int>(const chess::Board&)>;

/**
 * Pure Syzygy root move selection matching chessbot.syzygy.choose_root_move().
 * Evaluates legal moves in ascending UCI order using child WDL/DTZ probes.
 */
[[nodiscard]] std::optional<RootProbeResult> choose_root_move(
    const chess::Board& board,
    const ChildWdlProbeFn& probe_wdl,
    const ChildDtzProbeFn& probe_dtz = nullptr);

/**
 * Thread-safe wrapper around Fathom Syzygy tablebases matching chessbot.syzygy.SyzygyTablebase.
 * If the configured path is empty or missing `.rtbw` tables, `available()` is false and
 * all probes gracefully return `std::nullopt`.
 */
class SyzygyTablebase {
   public:
    SyzygyTablebase() = default;
    explicit SyzygyTablebase(std::string_view paths);
    ~SyzygyTablebase();

    SyzygyTablebase(const SyzygyTablebase&) = delete;
    SyzygyTablebase& operator=(const SyzygyTablebase&) = delete;
    SyzygyTablebase(SyzygyTablebase&& other) noexcept;
    SyzygyTablebase& operator=(SyzygyTablebase&& other) noexcept;

    /** Initialize (or reload) tablebases from `paths`. Returns true iff tables are available. */
    bool init(std::string_view paths);

    /** Release tablebases owned by this instance and reset to unavailable. */
    void close() noexcept;

    [[nodiscard]] bool available() const noexcept { return enabled_; }
    [[nodiscard]] bool enabled() const noexcept { return enabled_; }
    [[nodiscard]] int max_pieces() const noexcept { return max_pieces_; }
    [[nodiscard]] bool has_dtz() const noexcept { return has_dtz_; }
    [[nodiscard]] const std::string& reason() const noexcept { return reason_; }
    [[nodiscard]] const std::vector<std::string>& paths() const noexcept { return paths_; }
    [[nodiscard]] std::uint64_t tb_hits() const noexcept {
        return tb_hits_.load(std::memory_order_relaxed);
    }
    void reset_tb_hits() noexcept { tb_hits_.store(0, std::memory_order_relaxed); }

    /** Probe raw WDL (-2..+2, rule50=0) from `board.sideToMove()` POV, or nullopt if uncovered. */
    [[nodiscard]] std::optional<int> probe_wdl_raw(const chess::Board& board) const;

    /** Probe raw Fathom DTZ (rule50=0) from `board.sideToMove()` POV, or nullopt if uncovered. */
    [[nodiscard]] std::optional<int> probe_dtz_raw(const chess::Board& board) const;

    /** Probe leaf value (+1.0 / 0.0 / -1.0) with 50-move adjustment, or nullopt if uncovered. */
    [[nodiscard]] std::optional<double> probe_wdl_value(const chess::Board& board) const;

    /** Probe root best move, normalized value, DTZ, and move classifications, or nullopt if uncovered. */
    [[nodiscard]] std::optional<RootProbeResult> probe_root(const chess::Board& board) const;

   private:
    std::vector<std::string> paths_;
    bool enabled_ = false;
    int max_pieces_ = 0;
    bool has_dtz_ = false;
    std::string reason_ = "no Syzygy directory configured";
    mutable std::atomic<std::uint64_t> tb_hits_{0};
};

}  // namespace lapis
