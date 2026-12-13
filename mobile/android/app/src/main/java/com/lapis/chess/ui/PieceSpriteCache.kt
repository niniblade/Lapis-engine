package com.lapis.chess.ui

import android.content.Context
import android.graphics.BitmapFactory
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext

private val PIECE_FILENAME_CANDIDATES: Map<Char, List<String>> = mapOf(
    'P' to listOf("wP.png", "wp.png", "w_p.png", "white_pawn.png", "white-pawn.png", "pawn_w.png", "pawn-w.png"),
    'N' to listOf("wN.png", "wn.png", "w_n.png", "white_knight.png", "white-knight.png", "knight_w.png", "knight-w.png"),
    'B' to listOf("wB.png", "wb.png", "w_b.png", "white_bishop.png", "white-bishop.png", "bishop_w.png", "bishop-w.png"),
    'R' to listOf("wR.png", "wr.png", "w_r.png", "white_rook.png", "white-rook.png", "rook_w.png", "rook-w.png"),
    'Q' to listOf("wQ.png", "wq.png", "w_q.png", "white_queen.png", "white-queen.png", "queen_w.png", "queen-w.png"),
    'K' to listOf("wK.png", "wk.png", "w_k.png", "white_king.png", "white-king.png", "king_w.png", "king-w.png"),
    'p' to listOf("bP.png", "bp.png", "b_p.png", "black_pawn.png", "black-pawn.png", "pawn_b.png", "pawn-b.png"),
    'n' to listOf("bN.png", "bn.png", "b_n.png", "black_knight.png", "black-knight.png", "knight_b.png", "knight-b.png"),
    'b' to listOf("bB.png", "bb.png", "b_b.png", "black_bishop.png", "black-bishop.png", "bishop_b.png", "bishop-b.png"),
    'r' to listOf("bR.png", "br.png", "b_r.png", "black_rook.png", "black-rook.png", "rook_b.png", "rook-b.png"),
    'q' to listOf("bQ.png", "bq.png", "b_q.png", "black_queen.png", "black-queen.png", "queen_b.png", "queen-b.png"),
    'k' to listOf("bK.png", "bk.png", "b_k.png", "black_king.png", "black-king.png", "king_b.png", "king-b.png")
)

fun loadPieceSprites(context: Context): Map<Char, ImageBitmap> {
    val available = context.assets.list("pieces").orEmpty()
    if (available.isEmpty()) return emptyMap()

    val byLower = available.associateBy { it.lowercase() }
    val loaded = mutableMapOf<Char, ImageBitmap>()

    for ((pieceChar, candidates) in PIECE_FILENAME_CANDIDATES) {
        val matchedName = candidates.firstNotNullOfOrNull { byLower[it.lowercase()] } ?: continue
        try {
            context.assets.open("pieces/$matchedName").use { stream ->
                BitmapFactory.decodeStream(stream)?.asImageBitmap()?.let { bmp ->
                    loaded[pieceChar] = bmp
                }
            }
        } catch (_: Throwable) {
        }
    }
    return loaded
}

@Composable
fun rememberPieceSprites(): Map<Char, ImageBitmap> {
    val context = LocalContext.current
    return remember(context) { loadPieceSprites(context) }
}
