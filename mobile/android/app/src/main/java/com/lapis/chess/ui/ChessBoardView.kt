package com.lapis.chess.ui

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Fill
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.tanh

@Composable
fun EvaluationBar(
    scoreCp: Int,
    isMate: Boolean,
    mateIn: Int,
    fromSyzygy: Boolean,
    flipped: Boolean,
    modifier: Modifier = Modifier
) {
    val rawWhiteShare = when {
        isMate && mateIn > 0 -> 1.0f
        isMate && mateIn < 0 -> 0.0f
        fromSyzygy && scoreCp > 0 -> 1.0f
        fromSyzygy && scoreCp < 0 -> 0.0f
        else -> (0.5 + 0.5 * tanh(scoreCp / 450.0)).toFloat().coerceIn(0.04f, 0.96f)
    }
    val whiteShare by animateFloatAsState(targetValue = rawWhiteShare, label = "evalBar")

    val label = when {
        isMate -> "M${kotlin.math.abs(mateIn)}"
        fromSyzygy && scoreCp > 0 -> "TB+"
        fromSyzygy && scoreCp < 0 -> "TB-"
        fromSyzygy -> "TB="
        else -> {
            val pawns = kotlin.math.abs(scoreCp) / 100.0
            String.format("%.1f", pawns)
        }
    }

    val whiteIsWinning = if (isMate) mateIn > 0 else scoreCp >= 0

    Box(
        modifier = modifier
            .width(26.dp)
            .fillMaxHeight()
            .clip(RoundedCornerShape(6.dp))
            .background(Color(0xFF1F1E1B))
    ) {
        Column(modifier = Modifier.fillMaxSize()) {
            val topWeight = if (flipped) whiteShare else (1f - whiteShare)
            val bottomWeight = 1f - topWeight
            if (topWeight > 0.001f) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(topWeight)
                        .background(if (flipped) Color(0xFFE8E6E1) else Color(0xFF2B2926))
                )
            }
            if (bottomWeight > 0.001f) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(bottomWeight)
                        .background(if (flipped) Color(0xFF2B2926) else Color(0xFFE8E6E1))
                )
            }
        }

        Text(
            text = label,
            color = if (whiteIsWinning) Color(0xFF161512) else Color(0xFFE8E6E1),
            fontSize = 9.sp,
            fontWeight = FontWeight.Bold,
            modifier = Modifier
                .align(if (whiteIsWinning != flipped) Alignment.BottomCenter else Alignment.TopCenter)
                .padding(vertical = 4.dp)
        )
    }
}

@Composable
fun ChessBoardView(
    fen: String,
    legalMoves: List<String>,
    selectedSquare: Int?,
    lastMove: Pair<Int, Int>?,
    inCheck: Boolean,
    flipped: Boolean,
    pvArrows: List<Pair<Int, Int>>,
    onSquareTap: (Int) -> Unit,
    onPieceDrag: (Int, Int) -> Unit,
    modifier: Modifier = Modifier
) {
    val pieces = remember(fen) { SquareUtils.parseBoardPieces(fen) }
    val whiteTurn = remember(fen) { SquareUtils.isWhiteToMove(fen) }
    val sprites = rememberPieceSprites()
    val textMeasurer = rememberTextMeasurer()

    val legalTargets = remember(selectedSquare, legalMoves) {
        if (selectedSquare == null) emptySet()
        else legalMoves.mapNotNull { uci ->
            val p = SquareUtils.parseUciMove(uci)
            if (p != null && p.first == selectedSquare) p.second else null
        }.toSet()
    }

    var dragFromSq by remember { mutableStateOf<Int?>(null) }
    var dragOffset by remember { mutableStateOf(Offset.Zero) }

    val lightSqColor = Color(0xFF9E9B93)
    val darkSqColor = Color(0xFF4B4E54)
    val selectedColor = Color(0xAA81B64C)
    val lastMoveColor = Color(0x77D4B13B)

    BoxWithConstraints(
        modifier = modifier
            .aspectRatio(1f)
            .clip(RoundedCornerShape(8.dp))
    ) {
        val boardPx = constraints.maxWidth.toFloat()
        val sqPx = boardPx / 8f

        fun offsetToSquare(pos: Offset): Int {
            val col = (pos.x / sqPx).toInt().coerceIn(0, 7)
            val row = (pos.y / sqPx).toInt().coerceIn(0, 7)
            val file = if (flipped) 7 - col else col
            val rank = if (flipped) row else 7 - row
            return rank * 8 + file
        }

        fun squareTopLeft(sq: Int): Offset {
            val file = sq % 8
            val rank = sq / 8
            val col = if (flipped) 7 - file else file
            val row = if (flipped) rank else 7 - rank
            return Offset(col * sqPx, row * sqPx)
        }

        Canvas(
            modifier = Modifier
                .fillMaxSize()
                .pointerInput(fen, flipped, selectedSquare) {
                    detectTapGestures { offset ->
                        onSquareTap(offsetToSquare(offset))
                    }
                }
                .pointerInput(fen, flipped) {
                    detectDragGestures(
                        onDragStart = { start ->
                            val sq = offsetToSquare(start)
                            val p = pieces[sq]
                            val own = if (whiteTurn) p.isUpperCase() else p.isLowerCase()
                            if (own) {
                                dragFromSq = sq
                                dragOffset = start
                                onSquareTap(sq)
                            }
                        },
                        onDrag = { change, _ ->
                            change.consume()
                            dragOffset = change.position
                        },
                        onDragEnd = {
                            val from = dragFromSq
                            if (from != null) {
                                val to = offsetToSquare(dragOffset)
                                onPieceDrag(from, to)
                            }
                            dragFromSq = null
                        },
                        onDragCancel = {
                            dragFromSq = null
                        }
                    )
                }
        ) {
            // 1. Squares + Highlights
            for (sq in 0..63) {
                val file = sq % 8
                val rank = sq / 8
                val isLight = (file + rank) % 2 == 1
                val topLeft = squareTopLeft(sq)

                drawRect(
                    color = if (isLight) lightSqColor else darkSqColor,
                    topLeft = topLeft,
                    size = Size(sqPx, sqPx)
                )

                if (lastMove != null && (sq == lastMove.first || sq == lastMove.second)) {
                    drawRect(color = lastMoveColor, topLeft = topLeft, size = Size(sqPx, sqPx))
                }
                if (selectedSquare == sq) {
                    drawRect(color = selectedColor, topLeft = topLeft, size = Size(sqPx, sqPx))
                }

                val expectedKing = if (whiteTurn) 'K' else 'k'
                if (inCheck && pieces[sq] == expectedKing) {
                    drawCircle(
                        brush = Brush.radialGradient(
                            colors = listOf(Color(0xFFE53935), Color.Transparent),
                            center = Offset(topLeft.x + sqPx / 2f, topLeft.y + sqPx / 2f),
                            radius = sqPx * 0.55f
                        ),
                        radius = sqPx * 0.55f,
                        center = Offset(topLeft.x + sqPx / 2f, topLeft.y + sqPx / 2f)
                    )
                }
            }

            // 2. Rank & File coordinates
            for (i in 0..7) {
                val rankChar = if (flipped) ('1' + i) else ('8' - i)
                val fileChar = if (flipped) ('h' - i) else ('a' + i)
                val isDarkEdge = (i % 2 == 1)
                val coordColor = if (isDarkEdge) lightSqColor else darkSqColor

                drawText(
                    textMeasurer = textMeasurer,
                    text = rankChar.toString(),
                    style = TextStyle(color = coordColor, fontSize = 10.sp, fontWeight = FontWeight.Bold),
                    topLeft = Offset(3f, i * sqPx + 2f)
                )
                drawText(
                    textMeasurer = textMeasurer,
                    text = fileChar.toString(),
                    style = TextStyle(color = coordColor, fontSize = 10.sp, fontWeight = FontWeight.Bold),
                    topLeft = Offset((i + 1) * sqPx - 14f, 8 * sqPx - 18f)
                )
            }

            // 3. Static Pieces
            for (sq in 0..63) {
                if (sq == dragFromSq) continue
                val piece = pieces[sq]
                if (piece != '.') {
                    drawChessPiece(piece, squareTopLeft(sq), sqPx, sprites)
                }
            }

            // 4. Legal Move Dots & Capture Rings
            for (targetSq in legalTargets) {
                val tl = squareTopLeft(targetSq)
                val center = Offset(tl.x + sqPx / 2f, tl.y + sqPx / 2f)
                if (pieces[targetSq] == '.') {
                    drawCircle(
                        color = Color(0x66161512),
                        radius = sqPx * 0.16f,
                        center = center
                    )
                } else {
                    drawCircle(
                        color = Color(0x88161512),
                        radius = sqPx * 0.44f,
                        center = center,
                        style = Stroke(width = sqPx * 0.08f)
                    )
                }
            }

            // 5. Multi-PV Best Move Arrows Overlay (up to 5 lines)
            val arrowPalette = listOf(
                Color(0xCC81B64C),
                Color(0x994EA8DE),
                Color(0x88F4A261),
                Color(0x88B388EB),
                Color(0x884DB6AC)
            )
            pvArrows.asReversed().forEachIndexed { revIdx, (fromSq, toSq) ->
                val idx = pvArrows.lastIndex - revIdx
                val fTl = squareTopLeft(fromSq)
                val tTl = squareTopLeft(toSq)
                val start = Offset(fTl.x + sqPx / 2f, fTl.y + sqPx / 2f)
                val end = Offset(tTl.x + sqPx / 2f, tTl.y + sqPx / 2f)
                val arrowColor = arrowPalette[idx.coerceIn(0, arrowPalette.lastIndex)]
                val scale = if (idx == 0) 1.0f else 0.78f
                drawBoardArrow(start, end, sqPx * scale, arrowColor)
            }

            // 6. Actively Dragged Piece
            if (dragFromSq != null) {
                val piece = pieces[dragFromSq!!]
                if (piece != '.') {
                    drawChessPiece(
                        piece,
                        Offset(dragOffset.x - sqPx * 0.55f, dragOffset.y - sqPx * 0.65f),
                        sqPx * 1.1f,
                        sprites
                    )
                }
            }
        }
    }
}

private fun DrawScope.drawBoardArrow(start: Offset, end: Offset, sqPx: Float, color: Color) {
    val angle = atan2(end.y - start.y, end.x - start.x)
    val headLen = sqPx * 0.34f
    val lineEnd = Offset(
        end.x - cos(angle) * (headLen * 0.65f),
        end.y - sin(angle) * (headLen * 0.65f)
    )
    drawLine(
        color = color,
        start = start,
        end = lineEnd,
        strokeWidth = sqPx * 0.14f,
        cap = StrokeCap.Round
    )
    val path = Path().apply {
        moveTo(end.x, end.y)
        lineTo(
            end.x - headLen * cos(angle - 0.52f),
            end.y - headLen * sin(angle - 0.52f)
        )
        lineTo(
            end.x - headLen * cos(angle + 0.52f),
            end.y - headLen * sin(angle + 0.52f)
        )
        close()
    }
    drawPath(path = path, color = color, style = Fill)
}

fun DrawScope.drawChessPiece(
    piece: Char,
    topLeft: Offset,
    size: Float,
    sprites: Map<Char, ImageBitmap> = emptyMap()
) {
    val sprite = sprites[piece]
    if (sprite != null) {
        val pad = (size * 0.06f).roundToInt()
        val dim = (size - pad * 2).roundToInt().coerceAtLeast(1)
        drawImage(
            image = sprite,
            dstOffset = IntOffset(topLeft.x.roundToInt() + pad, topLeft.y.roundToInt() + pad),
            dstSize = IntSize(dim, dim)
        )
        return
    }

    // Fallback vector glyph if PNG sprite was not matched
    val isWhite = piece.isUpperCase()
    val fill = if (isWhite) Color(0xFFF8F7F4) else Color(0xFF1D1C1A)
    val stroke = if (isWhite) Color(0xFF1D1C1A) else Color(0xFFD5D2CA)
    val strokeW = size * 0.042f

    val ox = topLeft.x
    val oy = topLeft.y
    fun x(f: Float) = ox + f * size
    fun y(f: Float) = oy + f * size

    val path = Path()
    when (piece.uppercaseChar()) {
        'P' -> {
            path.moveTo(x(0.26f), y(0.84f))
            path.lineTo(x(0.74f), y(0.84f))
            path.lineTo(x(0.68f), y(0.73f))
            path.lineTo(x(0.58f), y(0.66f))
            path.lineTo(x(0.56f), y(0.47f))
            path.lineTo(x(0.62f), y(0.43f))
            path.lineTo(x(0.38f), y(0.43f))
            path.lineTo(x(0.44f), y(0.47f))
            path.lineTo(x(0.42f), y(0.66f))
            path.lineTo(x(0.32f), y(0.73f))
            path.close()
            drawPath(path, fill, style = Fill)
            drawPath(path, stroke, style = Stroke(width = strokeW))
            drawCircle(fill, radius = size * 0.13f, center = Offset(x(0.50f), y(0.30f)))
            drawCircle(stroke, radius = size * 0.13f, center = Offset(x(0.50f), y(0.30f)), style = Stroke(width = strokeW))
        }
        'R' -> {
            path.moveTo(x(0.24f), y(0.84f))
            path.lineTo(x(0.76f), y(0.84f))
            path.lineTo(x(0.71f), y(0.73f))
            path.lineTo(x(0.64f), y(0.68f))
            path.lineTo(x(0.64f), y(0.36f))
            path.lineTo(x(0.72f), y(0.30f))
            path.lineTo(x(0.72f), y(0.18f))
            path.lineTo(x(0.61f), y(0.18f))
            path.lineTo(x(0.61f), y(0.24f))
            path.lineTo(x(0.54f), y(0.24f))
            path.lineTo(x(0.54f), y(0.18f))
            path.lineTo(x(0.46f), y(0.18f))
            path.lineTo(x(0.46f), y(0.24f))
            path.lineTo(x(0.39f), y(0.24f))
            path.lineTo(x(0.39f), y(0.18f))
            path.lineTo(x(0.28f), y(0.18f))
            path.lineTo(x(0.28f), y(0.30f))
            path.lineTo(x(0.36f), y(0.36f))
            path.lineTo(x(0.36f), y(0.68f))
            path.lineTo(x(0.29f), y(0.73f))
            path.close()
            drawPath(path, fill, style = Fill)
            drawPath(path, stroke, style = Stroke(width = strokeW))
        }
        'N' -> {
            path.moveTo(x(0.25f), y(0.84f))
            path.lineTo(x(0.75f), y(0.84f))
            path.lineTo(x(0.70f), y(0.72f))
            path.cubicTo(x(0.72f), y(0.52f), x(0.66f), y(0.26f), x(0.46f), y(0.20f))
            path.lineTo(x(0.42f), y(0.13f))
            path.lineTo(x(0.36f), y(0.21f))
            path.lineTo(x(0.23f), y(0.38f))
            path.lineTo(x(0.28f), y(0.47f))
            path.lineTo(x(0.42f), y(0.42f))
            path.cubicTo(x(0.44f), y(0.54f), x(0.34f), y(0.62f), x(0.30f), y(0.72f))
            path.close()
            drawPath(path, fill, style = Fill)
            drawPath(path, stroke, style = Stroke(width = strokeW))
            drawCircle(stroke, radius = size * 0.028f, center = Offset(x(0.37f), y(0.31f)))
        }
        'B' -> {
            path.moveTo(x(0.24f), y(0.84f))
            path.lineTo(x(0.76f), y(0.84f))
            path.lineTo(x(0.68f), y(0.73f))
            path.cubicTo(x(0.68f), y(0.52f), x(0.62f), y(0.34f), x(0.50f), y(0.22f))
            path.cubicTo(x(0.38f), y(0.34f), x(0.32f), y(0.52f), x(0.32f), y(0.73f))
            path.close()
            drawPath(path, fill, style = Fill)
            drawPath(path, stroke, style = Stroke(width = strokeW))
            drawCircle(fill, radius = size * 0.055f, center = Offset(x(0.50f), y(0.16f)))
            drawCircle(stroke, radius = size * 0.055f, center = Offset(x(0.50f), y(0.16f)), style = Stroke(width = strokeW))
        }
        'Q' -> {
            path.moveTo(x(0.24f), y(0.84f))
            path.lineTo(x(0.76f), y(0.84f))
            path.lineTo(x(0.70f), y(0.71f))
            path.lineTo(x(0.78f), y(0.32f))
            path.lineTo(x(0.62f), y(0.50f))
            path.lineTo(x(0.58f), y(0.24f))
            path.lineTo(x(0.50f), y(0.48f))
            path.lineTo(x(0.42f), y(0.24f))
            path.lineTo(x(0.38f), y(0.50f))
            path.lineTo(x(0.22f), y(0.32f))
            path.lineTo(x(0.30f), y(0.71f))
            path.close()
            drawPath(path, fill, style = Fill)
            drawPath(path, stroke, style = Stroke(width = strokeW))
        }
        'K' -> {
            drawLine(stroke, Offset(x(0.50f), y(0.10f)), Offset(x(0.50f), y(0.26f)), strokeWidth = strokeW * 1.2f)
            drawLine(stroke, Offset(x(0.43f), y(0.17f)), Offset(x(0.57f), y(0.17f)), strokeWidth = strokeW * 1.2f)
            path.moveTo(x(0.24f), y(0.84f))
            path.lineTo(x(0.76f), y(0.84f))
            path.lineTo(x(0.70f), y(0.71f))
            path.cubicTo(x(0.78f), y(0.46f), x(0.64f), y(0.26f), x(0.50f), y(0.28f))
            path.cubicTo(x(0.36f), y(0.26f), x(0.22f), y(0.46f), x(0.30f), y(0.71f))
            path.close()
            drawPath(path, fill, style = Fill)
            drawPath(path, stroke, style = Stroke(width = strokeW))
        }
    }
}

@Composable
fun PromotionDialog(
    isWhite: Boolean,
    onSelect: (Char) -> Unit,
    onDismiss: () -> Unit
) {
    val sprites = rememberPieceSprites()
    val choices = if (isWhite) listOf('Q', 'R', 'B', 'N') else listOf('q', 'r', 'b', 'n')
    Dialog(onDismissRequest = onDismiss) {
        Surface(
            shape = RoundedCornerShape(14.dp),
            color = Color(0xFF262421)
        ) {
            Row(
                modifier = Modifier.padding(12.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                choices.forEach { piece ->
                    Box(
                        modifier = Modifier
                            .size(60.dp)
                            .clip(RoundedCornerShape(8.dp))
                            .background(Color(0xFF383531))
                            .clickable { onSelect(piece) },
                        contentAlignment = Alignment.Center
                    ) {
                        Canvas(modifier = Modifier.size(48.dp)) {
                            drawChessPiece(piece, Offset.Zero, size.width, sprites)
                        }
                    }
                }
            }
        }
    }
}
