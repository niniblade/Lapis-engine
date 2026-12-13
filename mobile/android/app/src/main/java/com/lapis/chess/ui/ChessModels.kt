package com.lapis.chess.ui

import com.lapis.chess.engine.EngineConfig
import com.lapis.chess.engine.LiveSearchTelemetry

enum class PlayerSide(val label: String) {
    WHITE("Play White"),
    BLACK("Play Black"),
    ANALYSIS("Analysis")
}

enum class SearchMode(val label: String) {
    NODES("Simulations"),
    MOVETIME("Move Time"),
    CLOCK("Clock"),
    ANALYSIS("Infinite")
}

data class MoveRecord(
    val ply: Int,
    val uci: String,
    val fenAfter: String,
    val isCapture: Boolean,
    val inCheck: Boolean
)

data class GameUiState(
    val isInitializing: Boolean = true,
    val initError: String? = null,
    val startFen: String = INITIAL_FEN,
    val currentFen: String = INITIAL_FEN,
    val legalMoves: List<String> = emptyList(),
    val selectedSquare: Int? = null,
    val pendingPromotion: Pair<Int, Int>? = null, // (fromSq, toSq)
    val lastMove: Pair<Int, Int>? = null,
    val inCheck: Boolean = false,
    val gameStatus: String = "ONGOING", // ONGOING, CHECKMATE, STALEMATE, etc.
    val moveHistory: List<MoveRecord> = emptyList(),
    val boardFlipped: Boolean = false,
    val playerSide: PlayerSide = PlayerSide.WHITE,
    val searchMode: SearchMode = SearchMode.NODES,
    val targetNodes: Long = 800L,
    val moveTimeMs: Long = 1000L,
    val baseTimeMs: Long = 300_000L, // 5 min
    val incrementMs: Long = 3_000L,  // 3 sec
    val whiteTimeMs: Long = 300_000L,
    val blackTimeMs: Long = 300_000L,
    val engineConfig: EngineConfig = EngineConfig(),
    val isThinking: Boolean = false,
    val evalScoreCp: Int = 0,
    val evalIsMate: Boolean = false,
    val evalMateIn: Int = 0,
    val fromSyzygy: Boolean = false,
    val telemetry: LiveSearchTelemetry? = null,
    val pvArrows: List<Pair<Int, Int>> = emptyList(),
    val syzygyDir: String = "",
    val syzygyFileCount: Int = 0,
    val tbDownloadProgress: String? = null
) {
    companion object {
        const val INITIAL_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    }
}

object SquareUtils {
    // Square index: 0 = a1, 7 = h1, 56 = a8, 63 = h8
    fun parseUciSquare(sq: String): Int {
        if (sq.length < 2) return -1
        val file = sq[0] - 'a'
        val rank = sq[1] - '1'
        if (file !in 0..7 || rank !in 0..7) return -1
        return rank * 8 + file
    }

    fun toUciSquare(sq: Int): String {
        val file = 'a' + (sq % 8)
        val rank = '1' + (sq / 8)
        return "$file$rank"
    }

    fun parseUciMove(uci: String): Pair<Int, Int>? {
        if (uci.length < 4) return null
        val from = parseUciSquare(uci.substring(0, 2))
        val to = parseUciSquare(uci.substring(2, 4))
        return if (from in 0..63 && to in 0..63) (from to to) else null
    }

    fun isWhiteToMove(fen: String): Boolean {
        val parts = fen.split(' ')
        return parts.getOrElse(1) { "w" } == "w"
    }

    // Returns 64-char array indexed by sq (0=a1..63=h8), '.' for empty
    fun parseBoardPieces(fen: String): CharArray {
        val board = CharArray(64) { '.' }
        val placement = fen.substringBefore(' ')
        val ranks = placement.split('/')
        if (ranks.size != 8) return board
        for (rIdx in 0..7) {
            val rank = 7 - rIdx
            var file = 0
            for (ch in ranks[rIdx]) {
                if (ch.isDigit()) {
                    file += ch.digitToInt()
                } else if (file in 0..7) {
                    board[rank * 8 + file] = ch
                    file++
                }
            }
        }
        return board
    }
}
