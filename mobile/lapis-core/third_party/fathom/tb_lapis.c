#include "tb_lapis.h"

#include "tbprobe.c"

bool lapis_tb_init(const char* path) {
    return tb_init(path ? path : "");
}

void lapis_tb_free(void) {
    tb_free();
}

unsigned lapis_tb_max_pieces(void) {
    return TB_LARGEST;
}

bool lapis_tb_has_dtz(void) {
    return numDtz > 0;
}

bool lapis_tb_probe_wdl(
    uint64_t white,
    uint64_t black,
    uint64_t kings,
    uint64_t queens,
    uint64_t rooks,
    uint64_t bishops,
    uint64_t knights,
    uint64_t pawns,
    unsigned ep,
    bool turn,
    int* out_wdl) {
    Pos pos = {
        white,
        black,
        kings,
        queens,
        rooks,
        bishops,
        knights,
        pawns,
        0,
        (uint8_t)ep,
        turn,
    };
    int success = 0;
    int wdl = probe_wdl(&pos, &success);
    if (!success) {
        return false;
    }
    *out_wdl = wdl;
    return true;
}

bool lapis_tb_probe_dtz(
    uint64_t white,
    uint64_t black,
    uint64_t kings,
    uint64_t queens,
    uint64_t rooks,
    uint64_t bishops,
    uint64_t knights,
    uint64_t pawns,
    unsigned ep,
    bool turn,
    int* out_dtz) {
    Pos pos = {
        white,
        black,
        kings,
        queens,
        rooks,
        bishops,
        knights,
        pawns,
        0,
        (uint8_t)ep,
        turn,
    };
    int success = 0;
    int dtz = probe_dtz(&pos, &success);
    if (!success) {
        return false;
    }
    *out_dtz = dtz;
    return true;
}
