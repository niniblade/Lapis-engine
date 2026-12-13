#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <chess.hpp>

#include "lapis/syzygy.hpp"
#include "parity_fixture.hpp"

namespace {

#ifndef LAPIS_DEFAULT_SYZYGY_DIR
#define LAPIS_DEFAULT_SYZYGY_DIR "assets/syzygy"
#endif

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

std::string resolve_syzygy_dir(int argc, char** argv) {
    if (argc > 1 && argv[1] && argv[1][0] != '\0') {
        return argv[1];
    }
    std::vector<std::string> candidates = {
        LAPIS_DEFAULT_SYZYGY_DIR,
        "assets/syzygy",
        "../../assets/syzygy",
    };
    for (const auto& c : candidates) {
        if (std::filesystem::is_directory(c)) {
            return c;
        }
    }
    return LAPIS_DEFAULT_SYZYGY_DIR;
}

std::string resolve_fixture_path(int argc, char** argv) {
    if (argc > 2 && argv[2] && argv[2][0] != '\0') {
        return argv[2];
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

std::string child_uci(const chess::Board& child) {
    // Look up move via FEN? Better: track by child FEN key in synthetic tests.
    return child.getFen(false);
}

void test_pure_helpers_and_selection_rules() {
    // clock_adjusted_wdl table
    CHECK(lapis::clock_adjusted_wdl(-2, -10, 0) == -2, "win with fresh clock");
    CHECK(lapis::clock_adjusted_wdl(-2, -10, 90) == -2, "100 exactly still in time");
    CHECK(lapis::clock_adjusted_wdl(-2, -10, 91) == 0, "101 becomes draw");
    CHECK(lapis::clock_adjusted_wdl(2, 10, 95) == 0, "loss > 100 becomes draw");
    CHECK(lapis::clock_adjusted_wdl(1, 101, 0) == 0, "cursed win -> 0");
    CHECK(lapis::clock_adjusted_wdl(-1, -101, 0) == 0, "blessed loss -> 0");
    CHECK(lapis::clock_adjusted_wdl(0, 0, 0) == 0, "draw -> 0");
    CHECK(lapis::clock_adjusted_wdl(-2, std::nullopt, 99) == -2, "no DTZ falls back to WDL");

    CHECK(lapis::wdl_value(-2) == -1.0, "wdl -2");
    CHECK(lapis::wdl_value(0) == 0.0, "wdl 0");
    CHECK(lapis::wdl_value(2) == 1.0, "wdl 2");
    CHECK(lapis::wdl_value(1) == 0.0, "wdl 1");
    CHECK(lapis::wdl_value(-1) == 0.0, "wdl -1");

    // is_probeable & infer_max_pieces
    CHECK(!lapis::is_probeable(chess::Board(), 32), "castling rights rejected");
    chess::Board kqk("k7/8/8/8/8/8/5K2/6Q1 w - - 0 1");
    CHECK(lapis::is_probeable(kqk, 5), "kqk <= 5");
    CHECK(!lapis::is_probeable(kqk, 2), "kqk > 2");
    chess::Board fifty("k7/8/8/8/8/8/5K2/6Q1 w - - 100 1");
    CHECK(!lapis::is_probeable(fifty, 5), "halfmove 100 rejected");
    CHECK(lapis::infer_max_pieces({"KQvK.rtbw", "KQvKR.rtbw", "KQvKR.rtbz"}) == 4,
          "infer_max_pieces 4");
    CHECK(lapis::infer_max_pieces({}) == 0, "infer_max_pieces empty");

    // Helper to map legal moves -> child FEN for synthetic probes
    auto make_child_map = [](const chess::Board& board,
                             const std::map<std::string, std::optional<int>>& by_uci) {
        std::map<std::string, std::optional<int>> by_fen;
        chess::Movelist moves;
        chess::movegen::legalmoves(moves, board);
        for (const auto m : moves) {
            chess::Board c = board;
            c.makeMove(m);
            const auto it = by_uci.find(chess::uci::moveToUci(m));
            if (it != by_uci.end()) {
                by_fen[child_uci(c)] = it->second;
            }
        }
        return by_fen;
    };

    // 1. Fastest win selected
    {
        chess::Board b("8/8/8/8/8/8/8/K6k w - - 0 1");
        auto wdl_map = make_child_map(b, {{"a1a2", -2}, {"a1b1", -2}, {"a1b2", -2}});
        auto dtz_map = make_child_map(b, {{"a1a2", -5}, {"a1b1", -2}, {"a1b2", -3}});
        auto res = lapis::choose_root_move(
            b,
            [&](const chess::Board& c) { return wdl_map.at(child_uci(c)); },
            [&](const chess::Board& c) { return dtz_map.at(child_uci(c)); });
        CHECK(res.has_value(), "fastest win hit");
        CHECK(chess::uci::moveToUci(res->move) == "a1b1", "fastest win move");
        CHECK(res->value == 1.0 && res->dtz == 2 && res->tbhits == 3, "fastest win values");
    }

    // 2. Loss maximizes resistance
    {
        chess::Board b("8/8/8/8/8/8/8/K6k w - - 0 1");
        auto wdl_map = make_child_map(b, {{"a1a2", 2}, {"a1b1", 2}, {"a1b2", 2}});
        auto dtz_map = make_child_map(b, {{"a1a2", 2}, {"a1b1", 5}, {"a1b2", 3}});
        auto res = lapis::choose_root_move(
            b,
            [&](const chess::Board& c) { return wdl_map.at(child_uci(c)); },
            [&](const chess::Board& c) { return dtz_map.at(child_uci(c)); });
        CHECK(res.has_value(), "loss hit");
        CHECK(chess::uci::moveToUci(res->move) == "a1b1", "max resistance move");
        CHECK(res->value == -1.0 && res->dtz == -5, "loss value/dtz");
    }

    // 3. Cursed win loses to true draw
    {
        chess::Board b("8/8/8/8/8/8/8/K6k w - - 0 1");
        auto wdl_map = make_child_map(b, {{"a1a2", -1}, {"a1b1", -1}, {"a1b2", 0}});
        auto dtz_map = make_child_map(b, {{"a1a2", -101}, {"a1b1", -110}, {"a1b2", 0}});
        auto res = lapis::choose_root_move(
            b,
            [&](const chess::Board& c) { return wdl_map.at(child_uci(c)); },
            [&](const chess::Board& c) { return dtz_map.at(child_uci(c)); });
        CHECK(res.has_value(), "cursed win vs draw hit");
        CHECK(chess::uci::moveToUci(res->move) == "a1b2", "true draw preferred over cursed win");
        CHECK(res->value == 0.0 && res->dtz == 0, "true draw value/dtz");
    }

    // 4. Halfmove clock downgrades slow win (95 + 1 + 10 = 106 > 100 -> 0.0)
    {
        chess::Board late("8/8/8/8/8/8/8/K6k w - - 95 1");
        auto wdl_map = make_child_map(late, {{"a1a2", -2}, {"a1b1", -2}, {"a1b2", -2}});
        auto dtz_map = make_child_map(late, {{"a1a2", -10}, {"a1b1", -10}, {"a1b2", -10}});
        auto res_late = lapis::choose_root_move(
            late,
            [&](const chess::Board& c) { return wdl_map.at(child_uci(c)); },
            [&](const chess::Board& c) { return dtz_map.at(child_uci(c)); });
        CHECK(res_late.has_value() && res_late->value == 0.0, "slow win downgraded to draw");

        chess::Board early("8/8/8/8/8/8/8/K6k w - - 80 1");
        auto wdl_e = make_child_map(early, {{"a1a2", -2}, {"a1b1", -2}, {"a1b2", -2}});
        auto dtz_e = make_child_map(early, {{"a1a2", -10}, {"a1b1", -10}, {"a1b2", -10}});
        auto res_early = lapis::choose_root_move(
            early,
            [&](const chess::Board& c) { return wdl_e.at(child_uci(c)); },
            [&](const chess::Board& c) { return dtz_e.at(child_uci(c)); });
        CHECK(res_early.has_value() && res_early->value == 1.0, "early win stays 1.0");
    }

    // 5. Missing table skipped cleanly
    {
        chess::Board b("8/8/8/8/8/8/8/K6k w - - 0 1");
        auto wdl_map = make_child_map(
            b, {{"a1a2", std::nullopt}, {"a1b1", -2}, {"a1b2", -2}});
        auto dtz_map = make_child_map(b, {{"a1a2", -1}, {"a1b1", -2}, {"a1b2", -3}});
        auto res = lapis::choose_root_move(
            b,
            [&](const chess::Board& c) { return wdl_map.at(child_uci(c)); },
            [&](const chess::Board& c) { return dtz_map.at(child_uci(c)); });
        CHECK(res.has_value() && chess::uci::moveToUci(res->move) == "a1b1" && res->value == 1.0,
              "skip missing child table");

        auto none_res = lapis::choose_root_move(
            b, [](const chess::Board&) -> std::optional<int> { return std::nullopt; });
        CHECK(!none_res.has_value(), "all missing returns nullopt");
    }

    // 6. Zeroing move breaks DTZ tie
    {
        chess::Board b("7k/8/8/8/8/8/1P6/K7 w - - 0 1");
        auto res = lapis::choose_root_move(
            b,
            [](const chess::Board&) -> std::optional<int> { return -2; },
            [](const chess::Board&) -> std::optional<int> { return -5; });
        CHECK(res.has_value(), "zeroing tie break hit");
        const std::string uci = chess::uci::moveToUci(res->move);
        CHECK(uci == "b2b3" || uci == "b2b4", "pawn move resets clock and breaks tie");
        CHECK(res->value == 1.0 && res->dtz == 5, "zeroing value/dtz");
    }
}

void test_graceful_fallback() {
    const chess::Board kqk("k7/8/8/8/8/8/5K2/6Q1 w - - 0 1");

    lapis::SyzygyTablebase uninit;
    CHECK(!uninit.available() && uninit.max_pieces() == 0, "default ctor unavailable");
    CHECK(!uninit.probe_root(kqk).has_value(), "default probe_root nullopt");
    CHECK(!uninit.probe_wdl_value(kqk).has_value(), "default probe_wdl_value nullopt");

    lapis::SyzygyTablebase empty("");
    CHECK(!empty.available() && empty.max_pieces() == 0, "empty path unavailable");
    CHECK(!empty.probe_root(kqk).has_value(), "empty path probe_root nullopt");

    lapis::SyzygyTablebase missing("/definitely/not/a/syzygy/directory");
    CHECK(!missing.available() && missing.max_pieces() == 0 && !missing.reason().empty(),
          "missing path unavailable");
    CHECK(!missing.probe_root(kqk).has_value(), "missing path probe_root nullopt");
    CHECK(!missing.probe_wdl_value(kqk).has_value(), "missing path probe_wdl_value nullopt");
}

void test_real_tables(const std::string& syzygy_dir, const std::string& fixture_path) {
    CHECK(std::filesystem::is_directory(syzygy_dir),
          "Syzygy directory does not exist: " + syzygy_dir);

    lapis::SyzygyTablebase tb(syzygy_dir);
    CHECK(tb.available(), "failed to initialize Syzygy from " + syzygy_dir + ": " + tb.reason());
    CHECK(tb.max_pieces() == 5, "expected 3-4-5 tables (max_pieces == 5)");
    CHECK(tb.has_dtz(), "expected DTZ tables (.rtbz)");

    // Ensure initializing a separate invalid instance does NOT clobber active `tb`.
    {
        lapis::SyzygyTablebase bogus("/definitely/not/here");
        CHECK(!bogus.available(), "bogus should be unavailable");
        CHECK(tb.available(), "bogus must not disable existing tb");
    }

    // 3-piece winning (KQvK, KRvK)
    for (const char* fen : {"k7/8/8/8/8/8/5K2/6Q1 w - - 0 1",
                            "k7/8/8/8/8/8/5K2/6R1 w - - 0 1"}) {
        chess::Board b(fen);
        const auto root = tb.probe_root(b);
        CHECK(root.has_value(), std::string("3-piece win root probe failed: ") + fen);
        CHECK(root->value == 1.0 && root->wdl == 2 && root->dtz > 0 && root->tbhits > 0,
              std::string("3-piece win value/dtz/tbhits mismatch: ") + fen);
        CHECK(b.isLegal(root->move), "root move must be legal");
        CHECK(!root->winning_moves.empty(), "expected winning_moves populated");
        const auto leaf = tb.probe_wdl_value(b);
        CHECK(leaf.has_value() && *leaf == 1.0, "3-piece win leaf value mismatch");
    }

    // 3-piece drawn (KBvK, KNvK)
    for (const char* fen : {"k7/8/8/8/8/8/5K2/6B1 w - - 0 1",
                            "k7/8/8/8/8/8/5K2/6N1 w - - 0 1"}) {
        chess::Board b(fen);
        const auto root = tb.probe_root(b);
        CHECK(root.has_value() && root->value == 0.0 && root->wdl == 0 && root->tbhits > 0,
              std::string("3-piece draw mismatch: ") + fen);
        CHECK(!root->drawing_moves.empty(), "expected drawing_moves populated");
        const auto leaf = tb.probe_wdl_value(b);
        CHECK(leaf.has_value() && *leaf == 0.0, "3-piece draw leaf mismatch");
    }

    // 3-piece losing (KQvK Black)
    {
        chess::Board b("k7/8/8/8/8/8/5K2/6Q1 b - - 0 1");
        const auto root = tb.probe_root(b);
        CHECK(root.has_value() && root->value == -1.0 && root->wdl == -2 && root->dtz < 0 &&
                  root->tbhits > 0,
              "3-piece loss mismatch");
        CHECK(!root->losing_moves.empty(), "expected losing_moves populated");
        const auto leaf = tb.probe_wdl_value(b);
        CHECK(leaf.has_value() && *leaf == -1.0, "3-piece loss leaf mismatch");
    }

    // Checkmate vs stalemate child selection (7k/5K2/8/5Q2/8/8/8/8 w - - 0 1 -> f5h3# vs f5g6 stalemate)
    {
        chess::Board b("7k/5K2/8/5Q2/8/8/8/8 w - - 0 1");
        const auto root = tb.probe_root(b);
        CHECK(root.has_value(), "mate-in-1 root failed");
        CHECK(root->value == 1.0 && root->dtz == 1 && root->tbhits > 0,
              "mate-in-1 must return value=1.0, dtz=1");
        CHECK(chess::uci::moveToUci(root->move) == "f5h3", "expected f5h3#");
        chess::Board child = b;
        child.makeMove(root->move);
        CHECK(child.isGameOver().first == chess::GameResultReason::CHECKMATE,
              "optimal move should deliver checkmate, not stalemate");
    }

    // 4-piece winning (KBvKN) & drawn (KBvKB) & losing (KQvKR)
    {
        chess::Board kb_kn("8/8/8/8/8/2K5/4B3/k4N2 w - - 0 1");
        const auto root = tb.probe_root(kb_kn);
        CHECK(root.has_value() && root->value == 1.0 && root->dtz == 41 && root->tbhits > 0,
              "4-piece KBvKN root mismatch");
        CHECK(chess::uci::moveToUci(root->move) == "e2a6", "4-piece KBvKN optimal move");
        const auto leaf = tb.probe_wdl_value(kb_kn);
        CHECK(leaf.has_value() && *leaf == 1.0, "4-piece KBvKN leaf mismatch");

        chess::Board kb_kb("8/8/8/8/8/2K5/4B3/k4B2 w - - 0 1");
        const auto draw_root = tb.probe_root(kb_kb);
        CHECK(draw_root.has_value() && draw_root->value == 0.0 && draw_root->tbhits > 0,
              "4-piece KBvKB draw mismatch");
        const auto draw_leaf = tb.probe_wdl_value(kb_kb);
        CHECK(draw_leaf.has_value() && *draw_leaf == 0.0, "4-piece KBvKB draw leaf mismatch");

        chess::Board kq_kr_loss("4k3/8/8/8/8/8/4r3/K2Q4 b - - 0 1");
        const auto loss_leaf = tb.probe_wdl_value(kq_kr_loss);
        CHECK(loss_leaf.has_value() && *loss_leaf == -1.0, "4-piece KQvKR black loss mismatch");
    }

    // 5-piece winning (KRBvKR), 50-move boundary, drawn (KQvKNN), and real cursed win (KBBvKN)
    {
        // KRBvKR: raw WDL=2, raw DTZ=69, root move d1e2, dtz=68
        chess::Board krb_kr("8/8/8/8/8/3K4/3R4/k2B2r1 w - - 0 1");
        const auto root = tb.probe_root(krb_kr);
        CHECK(root.has_value() && root->value == 1.0 && root->dtz == 68 && root->tbhits > 0,
              "5-piece KRBvKR root mismatch");
        CHECK(chess::uci::moveToUci(root->move) == "d1e2", "5-piece KRBvKR best move");
        const auto leaf = tb.probe_wdl_value(krb_kr);
        CHECK(leaf.has_value() && *leaf == 1.0, "5-piece KRBvKR leaf mismatch");

        // Exact 50-move boundary on KRBvKR (dtz=69): clock 31 (31+69=100) wins, clock 32 (32+69=101) draws.
        chess::Board hm31("8/8/8/8/8/3K4/3R4/k2B2r1 w - - 31 1");
        const auto leaf31 = tb.probe_wdl_value(hm31);
        CHECK(leaf31.has_value() && *leaf31 == 1.0, "5-piece clock 31 should still win");

        chess::Board hm32("8/8/8/8/8/3K4/3R4/k2B2r1 w - - 32 1");
        const auto leaf32 = tb.probe_wdl_value(hm32);
        CHECK(leaf32.has_value() && *leaf32 == 0.0, "5-piece clock 32 must downgrade to draw");

        // 5-piece drawn: KQvKNN
        chess::Board kq_knn("4k3/8/8/8/8/4K3/3Q4/2n2n2 w - - 0 1");
        const auto d_root = tb.probe_root(kq_knn);
        CHECK(d_root.has_value() && d_root->value == 0.0 && d_root->tbhits > 0,
              "5-piece KQvKNN root draw mismatch");
        const auto d_leaf = tb.probe_wdl_value(kq_knn);
        CHECK(d_leaf.has_value() && *d_leaf == 0.0, "5-piece KQvKNN leaf draw mismatch");

        // Real 5-piece cursed win: KBBvKN (wdl=+1, dtz=121 -> leaf 0.0, root prefers true draw a1a2)
        chess::Board cursed("8/8/8/8/8/3k4/8/K1BB2n1 w - - 0 1");
        const auto raw_wdl = tb.probe_wdl_raw(cursed);
        const auto raw_dtz = tb.probe_dtz_raw(cursed);
        CHECK(raw_wdl.has_value() && *raw_wdl == 1, "expected cursed win raw_wdl=1");
        CHECK(raw_dtz.has_value() && *raw_dtz == 121, "expected cursed win raw_dtz=121");
        const auto cursed_leaf = tb.probe_wdl_value(cursed);
        CHECK(cursed_leaf.has_value() && *cursed_leaf == 0.0, "cursed win leaf must be 0.0");
        const auto cursed_root = tb.probe_root(cursed);
        CHECK(cursed_root.has_value() && cursed_root->value == 0.0 && cursed_root->dtz == 0 &&
                  cursed_root->tbhits > 0,
              "cursed win root value/dtz mismatch");
        CHECK(chess::uci::moveToUci(cursed_root->move) == "a1a2",
              "cursed win root should prefer true draw a1a2");

        // Blessed loss for Black after White plays Kb1 (a1b1): raw_wdl=-1, raw_dtz=-120 -> leaf 0.0
        chess::Board blessed("8/8/8/8/8/3k4/8/1KBB2n1 b - - 1 1");
        const auto b_wdl = tb.probe_wdl_raw(blessed);
        const auto b_dtz = tb.probe_dtz_raw(blessed);
        CHECK(b_wdl.has_value() && *b_wdl == -1, "expected blessed loss raw_wdl=-1");
        CHECK(b_dtz.has_value() && *b_dtz == -120, "expected blessed loss raw_dtz=-120");
        const auto b_leaf = tb.probe_wdl_value(blessed);
        CHECK(b_leaf.has_value() && *b_leaf == 0.0, "blessed loss leaf must be 0.0");
    }

    // En passant endgame positions (4-piece EP draw choosing e5d6, and 5-piece EP win)
    {
        chess::Board ep_draw("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
        const auto ep_root = tb.probe_root(ep_draw);
        const auto ep_leaf = tb.probe_wdl_value(ep_draw);
        CHECK(ep_root.has_value() && ep_leaf.has_value() && *ep_leaf == 0.0 && ep_root->value == 0.0,
              "4-piece EP endgame should draw");
        CHECK(chess::uci::moveToUci(ep_root->move) == "e5d6",
              "4-piece EP endgame should prefer e5d6");

        chess::Board ep_win("4k3/8/8/3pP3/8/4K3/4P3/8 w - d6 0 1");
        const auto ep5_root = tb.probe_root(ep_win);
        const auto ep5_leaf = tb.probe_wdl_value(ep_win);
        CHECK(ep5_root.has_value() && ep5_leaf.has_value() && *ep5_leaf == 1.0 &&
                  ep5_root->value == 1.0 && ep5_root->dtz == 2,
              "5-piece EP endgame should win");
        CHECK(chess::uci::moveToUci(ep5_root->move) == "e3d4",
              "5-piece EP optimal move mismatch");
    }

    // Castling and 50-move >= 100 rejection
    {
        CHECK(!tb.probe_root(chess::Board()).has_value(), "startpos root rejected");
        CHECK(!tb.probe_wdl_value(chess::Board()).has_value(), "startpos leaf rejected");
        chess::Board castling("4k3/8/8/8/8/8/8/4K2R w K - 0 1");
        CHECK(!tb.probe_root(castling).has_value(), "castling rights root rejected");
        CHECK(!tb.probe_wdl_value(castling).has_value(), "castling rights leaf rejected");
        chess::Board hm100("4k3/8/8/8/8/8/8/K2Q4 w - - 100 1");
        CHECK(!tb.probe_root(hm100).has_value(), "halfmove 100 root rejected");
        CHECK(!tb.probe_wdl_value(hm100).has_value(), "halfmove 100 leaf rejected");
    }

    // Cross-check ALL 15 syzygy/* rows in mobile/fixtures/parity_100.bin against Python golden data
    int syzygy_rows_checked = 0;
    if (std::filesystem::is_regular_file(fixture_path)) {
        const auto rows = lapis::test_fixture::load_parity_fixture(fixture_path);
        for (const auto& row : rows) {
            if (row.bucket != "syzygy" || !row.tb.has_value()) {
                continue;
            }
            chess::Board b(row.fen);
            const auto raw_wdl = tb.probe_wdl_raw(b);
            CHECK(raw_wdl.has_value() && *raw_wdl == row.tb->wdl,
                  "raw WDL mismatch vs golden fixture on " + row.id);
            if (row.tb->dtz.has_value()) {
                const auto raw_dtz = tb.probe_dtz_raw(b);
                CHECK(raw_dtz.has_value() && *raw_dtz == *row.tb->dtz,
                      "raw DTZ mismatch vs golden fixture on " + row.id);
            }
            const auto root = tb.probe_root(b);
            if (row.tb->root_move.has_value()) {
                CHECK(root.has_value(), "expected root hit on " + row.id);
                CHECK(chess::uci::moveToUci(root->move) == *row.tb->root_move,
                      "root_move mismatch vs golden fixture on " + row.id);
                CHECK(root->value == *row.tb->root_value,
                      "root_value mismatch vs golden fixture on " + row.id);
                CHECK(root->tbhits > 0, "expected tbhits > 0 on " + row.id);
            } else {
                CHECK(!root.has_value(), "expected no root hit on " + row.id);
            }
            ++syzygy_rows_checked;
        }
    }
    CHECK(syzygy_rows_checked == 15, "expected 15 syzygy rows verified against golden fixture");
    CHECK(tb.tb_hits() > 0, "expected cumulative tb_hits() > 0");

    const auto total_hits = tb.tb_hits();
    tb.close();
    CHECK(!tb.available() && tb.max_pieces() == 0, "close() must disable tablebase");
    CHECK(!tb.probe_root(chess::Board("4k3/8/8/8/8/8/8/K2Q4 w - - 0 1")).has_value(),
          "probe after close() must return nullopt");

    std::cout << "PASS test_syzygy: 3/4/5-piece probes, cursed/blessed/clock rules, and "
              << syzygy_rows_checked << "/15 golden Syzygy rows matched (tb_hits=" << total_hits
              << ")\n";
}

}  // namespace

int main(int argc, char** argv) {
    test_pure_helpers_and_selection_rules();
    test_graceful_fallback();

    const std::string syzygy_dir = resolve_syzygy_dir(argc, argv);
    const std::string fixture_path = resolve_fixture_path(argc, argv);
    test_real_tables(syzygy_dir, fixture_path);
    return 0;
}
