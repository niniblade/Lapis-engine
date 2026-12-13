#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Initialize Fathom tablebases from a separator-delimited path string. */
bool lapis_tb_init(const char* path);

/** Release all memory and file mappings held by Fathom. */
void lapis_tb_free(void);

/** Maximum piece count covered by the currently loaded WDL tables (0 if none). */
unsigned lapis_tb_max_pieces(void);

/** Return true if at least one DTZ table (.rtbz) was loaded. */
bool lapis_tb_has_dtz(void);

/**
 * Probe raw WDL (-2..+2) ignoring the 50-move clock (rule50 = 0).
 * Returns true on success and stores the score in *out_wdl from `turn`'s POV.
 */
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
    int* out_wdl);

/**
 * Probe raw DTZ ignoring the 50-move clock (rule50 = 0), matching python-chess
 * signed DTZ with {+-1, +-101} offset encoding. Returns true on success.
 */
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
    int* out_dtz);

#ifdef __cplusplus
}
#endif
