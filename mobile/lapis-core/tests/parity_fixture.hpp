#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "json_min.hpp"
#include "lapis/encoder.hpp"

namespace lapis::test_fixture {

struct TbExpectation {
    int wdl = 0;
    std::optional<int> dtz;
    std::optional<std::string> root_move;
    std::optional<double> root_value;
};

struct ParityRow {
    std::string id;
    std::string bucket;
    std::string fen;
    bool turn = true;
    int halfmove = 0;
    std::optional<int> ep;
    std::vector<std::string> legal;
    std::vector<int> indices;
    std::string top1;
    int top1_index = -1;
    std::optional<std::string> mirror_of;
    std::optional<TbExpectation> tb;

    std::array<std::uint8_t, kInputSize> x_u8{};
    std::array<float, kInputSize> x_f32{};
    std::array<float, kNumActions> logits{};
    float value = 0.0f;
};

inline std::uint32_t read_u32_le(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(p[0]) |
           (static_cast<std::uint32_t>(p[1]) << 8U) |
           (static_cast<std::uint32_t>(p[2]) << 16U) |
           (static_cast<std::uint32_t>(p[3]) << 24U);
}

inline std::vector<ParityRow> load_parity_fixture(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("failed to open parity fixture: " + path);
    }
    const std::streamsize size = ifs.tellg();
    if (size < 52) {
        throw std::runtime_error("parity fixture too small: " + path);
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(size));
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), size)) {
        throw std::runtime_error("failed to read parity fixture: " + path);
    }

    if (std::memcmp(raw.data(), "LAPISPA1", 8) != 0) {
        throw std::runtime_error("bad magic in parity fixture");
    }
    const std::uint32_t n = read_u32_le(raw.data() + 8);
    if (n == 0) {
        throw std::runtime_error("parity fixture contains 0 rows");
    }

    struct Section {
        std::uint32_t off;
        std::uint32_t len;
    };
    std::array<Section, 5> secs{};
    for (std::size_t i = 0; i < 5; ++i) {
        const std::uint8_t* p = raw.data() + 12 + i * 8;
        secs[i].off = read_u32_le(p);
        secs[i].len = read_u32_le(p + 4);
        if (secs[i].off >= raw.size() || secs[i].len > raw.size() - secs[i].off) {
            throw std::runtime_error("invalid section bounds in parity fixture");
        }
    }

    const std::size_t expected_u8 = static_cast<std::size_t>(n) * kInputSize;
    const std::size_t expected_f32 = expected_u8 * sizeof(float);
    const std::size_t expected_logits = static_cast<std::size_t>(n) * kNumActions * sizeof(float);
    const std::size_t expected_values = static_cast<std::size_t>(n) * sizeof(float);

    if (secs[0].len != expected_u8 || secs[1].len != expected_f32 ||
        secs[2].len != expected_logits || secs[3].len != expected_values) {
        throw std::runtime_error("unexpected binary section byte length in parity fixture");
    }

    const std::string_view json_sv(reinterpret_cast<const char*>(raw.data() + secs[4].off), secs[4].len);
    const auto root_json = test_json::parse(json_sv);
    const auto& meta_arr = root_json.as_array();
    if (meta_arr.size() != n) {
        throw std::runtime_error("metadata row count mismatch");
    }

    std::vector<ParityRow> rows(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        const auto& obj = meta_arr[i];
        ParityRow& row = rows[i];
        row.id = obj.at("id").as_string();
        row.bucket = obj.at("bucket").as_string();
        row.fen = obj.at("fen").as_string();
        row.turn = obj.at("turn").as_bool();
        row.halfmove = static_cast<int>(obj.at("halfmove").as_int());
        if (const auto* ep = obj.find("ep"); ep && !ep->is_null()) {
            row.ep = static_cast<int>(ep->as_int());
        }
        for (const auto& u : obj.at("legal").as_array()) {
            row.legal.push_back(u.as_string());
        }
        for (const auto& idx : obj.at("indices").as_array()) {
            row.indices.push_back(static_cast<int>(idx.as_int()));
        }
        row.top1 = obj.at("top1").as_string();
        row.top1_index = static_cast<int>(obj.at("top1_index").as_int());
        if (const auto* m = obj.find("mirror_of"); m && !m->is_null()) {
            row.mirror_of = m->as_string();
        }
        if (const auto* tb = obj.find("tb"); tb && !tb->is_null()) {
            TbExpectation exp;
            exp.wdl = static_cast<int>(tb->at("wdl").as_int());
            if (const auto* dtz = tb->find("dtz"); dtz && !dtz->is_null()) {
                exp.dtz = static_cast<int>(dtz->as_int());
            }
            if (const auto* rm = tb->find("root_move"); rm && !rm->is_null()) {
                exp.root_move = rm->as_string();
            }
            if (const auto* rv = tb->find("root_value"); rv && !rv->is_null()) {
                exp.root_value = rv->as_double();
            }
            row.tb = std::move(exp);
        }

        std::memcpy(row.x_u8.data(), raw.data() + secs[0].off + static_cast<std::size_t>(i) * kInputSize,
                    kInputSize);
        std::memcpy(row.x_f32.data(),
                    raw.data() + secs[1].off + static_cast<std::size_t>(i) * kInputSize * sizeof(float),
                    kInputSize * sizeof(float));
        std::memcpy(row.logits.data(),
                    raw.data() + secs[2].off + static_cast<std::size_t>(i) * kNumActions * sizeof(float),
                    kNumActions * sizeof(float));
        std::memcpy(&row.value, raw.data() + secs[3].off + static_cast<std::size_t>(i) * sizeof(float),
                    sizeof(float));
    }
    return rows;
}

}  // namespace lapis::test_fixture
