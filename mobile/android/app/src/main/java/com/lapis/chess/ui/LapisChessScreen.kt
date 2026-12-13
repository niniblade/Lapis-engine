package com.lapis.chess.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.widget.Toast
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Undo
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.lapis.chess.engine.EngineConfig
import com.lapis.chess.engine.EnginePvLine
import kotlin.math.roundToInt

private val BgDark = Color(0xFF161512)
private val CardDark = Color(0xFF262421)
private val AccentGreen = Color(0xFF81B64C)
private val TextPrimary = Color(0xFFECEAE4)
private val TextMuted = Color(0xFF9E9B93)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun LapisChessScreen(vm: ChessViewModel = viewModel()) {
    val state by vm.uiState.collectAsState()
    val context = LocalContext.current

    var showSettings by remember { mutableStateOf(false) }
    var showFenDialog by remember { mutableStateOf(false) }

    if (state.isInitializing) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(BgDark),
            contentAlignment = Alignment.Center
        ) {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                CircularProgressIndicator(color = AccentGreen)
                Spacer(modifier = Modifier.height(14.dp))
                Text("Extracting XNNPACK Model & Syzygy Tables...", color = TextPrimary, fontSize = 14.sp)
            }
        }
        return
    }

    if (state.initError != null) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(BgDark)
                .padding(24.dp),
            contentAlignment = Alignment.Center
        ) {
            Text("Initialization Error: ${state.initError}", color = Color(0xFFE57373))
        }
        return
    }

    Scaffold(
        containerColor = BgDark,
        topBar = {
            TopAppBar(
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = BgDark,
                    titleContentColor = TextPrimary
                ),
                title = {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("Lapis Chess", fontWeight = FontWeight.Bold, fontSize = 18.sp)
                        Spacer(modifier = Modifier.width(8.dp))
                        Surface(
                            color = CardDark,
                            shape = RoundedCornerShape(6.dp)
                        ) {
                            Text(
                                text = "TB(${state.syzygyFileCount})",
                                color = AccentGreen,
                                fontSize = 11.sp,
                                modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp)
                            )
                        }
                    }
                },
                actions = {
                    IconButton(onClick = {
                        val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                        cm.setPrimaryClip(ClipData.newPlainText("FEN", state.currentFen))
                        Toast.makeText(context, "FEN copied", Toast.LENGTH_SHORT).show()
                    }) {
                        Icon(Icons.Filled.ContentCopy, contentDescription = "Copy FEN", tint = TextMuted)
                    }
                    IconButton(onClick = { showFenDialog = true }) {
                        Icon(Icons.Filled.Edit, contentDescription = "Load FEN", tint = TextMuted)
                    }
                    IconButton(onClick = { showSettings = true }) {
                        Icon(Icons.Filled.Settings, contentDescription = "Settings", tint = TextPrimary)
                    }
                }
            )
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(horizontal = 10.dp, vertical = 2.dp),
            verticalArrangement = Arrangement.SpaceBetween
        ) {
            // 1. Game Status & Telemetry Banner
            StatusAndTelemetryBar(state)

            // 2. Analysis Engine Toggle + Line Count Selector Bar
            AnalysisQuickControlsBar(
                isAnalysisMode = state.playerSide == PlayerSide.ANALYSIS,
                analysisEnabled = state.analysisEngineEnabled,
                numLines = state.engineConfig.multiPv,
                onToggleAnalysisEngine = vm::setAnalysisEngineEnabled,
                onSelectNumLines = vm::setMultiPvCount
            )

            // 3. Top Player Strip
            val topIsWhite = state.boardFlipped
            PlayerBar(
                name = if (topIsWhite) {
                    if (state.playerSide == PlayerSide.BLACK) "Lapis Engine (White)" else "White"
                } else {
                    if (state.playerSide == PlayerSide.WHITE) "Lapis Engine (Black)" else "Black"
                },
                timeMs = if (topIsWhite) state.whiteTimeMs else state.blackTimeMs,
                showClock = state.searchMode == SearchMode.CLOCK,
                isTurn = (SquareUtils.isWhiteToMove(state.currentFen) == topIsWhite) && state.gameStatus == "ONGOING",
                isThinking = state.isThinking && (SquareUtils.isWhiteToMove(state.currentFen) == topIsWhite)
            )

            // 4. Evaluation Bar + Board
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .wrapContentHeight(),
                verticalAlignment = Alignment.CenterVertically
            ) {
                EvaluationBar(
                    scoreCp = state.evalScoreCp,
                    isMate = state.evalIsMate,
                    mateIn = state.evalMateIn,
                    fromSyzygy = state.fromSyzygy,
                    flipped = state.boardFlipped,
                    modifier = Modifier.height(315.dp)
                )
                Spacer(modifier = Modifier.width(8.dp))
                ChessBoardView(
                    fen = state.currentFen,
                    legalMoves = state.legalMoves,
                    selectedSquare = state.selectedSquare,
                    lastMove = state.lastMove,
                    inCheck = state.inCheck,
                    flipped = state.boardFlipped,
                    pvArrows = state.pvArrows,
                    onSquareTap = vm::onSquareTapped,
                    onPieceDrag = vm::onPieceDragged,
                    modifier = Modifier.weight(1f)
                )
            }

            // 5. Bottom Player Strip
            val bottomIsWhite = !state.boardFlipped
            PlayerBar(
                name = if (bottomIsWhite) {
                    if (state.playerSide == PlayerSide.BLACK) "Lapis Engine (White)" else "White"
                } else {
                    if (state.playerSide == PlayerSide.WHITE) "Lapis Engine (Black)" else "Black"
                },
                timeMs = if (bottomIsWhite) state.whiteTimeMs else state.blackTimeMs,
                showClock = state.searchMode == SearchMode.CLOCK,
                isTurn = (SquareUtils.isWhiteToMove(state.currentFen) == bottomIsWhite) && state.gameStatus == "ONGOING",
                isThinking = state.isThinking && (SquareUtils.isWhiteToMove(state.currentFen) == bottomIsWhite)
            )

            // 6. Multi-PV Engine Lines Panel (when lines are available)
            if (state.multiPvLines.isNotEmpty()) {
                MultiPvPanel(
                    lines = state.multiPvLines.take(state.engineConfig.multiPv),
                    onPlayFirstMove = { uci -> vm.playUserMove(uci) }
                )
            }

            // 7. Horizontal Move Tape
            MoveHistoryStrip(state.moveHistory)

            // 8. Bottom Controls
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(bottom = 4.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                FilledTonalButton(
                    onClick = { vm.newGame() },
                    colors = ButtonDefaults.filledTonalButtonColors(containerColor = CardDark, contentColor = TextPrimary),
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.Filled.Refresh, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(4.dp))
                    Text("New", fontSize = 13.sp)
                }

                FilledTonalButton(
                    onClick = { vm.undoMove() },
                    enabled = state.moveHistory.isNotEmpty(),
                    colors = ButtonDefaults.filledTonalButtonColors(containerColor = CardDark, contentColor = TextPrimary),
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.AutoMirrored.Filled.Undo, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(4.dp))
                    Text("Undo", fontSize = 13.sp)
                }

                FilledTonalButton(
                    onClick = { vm.toggleFlipBoard() },
                    colors = ButtonDefaults.filledTonalButtonColors(containerColor = CardDark, contentColor = TextPrimary),
                    modifier = Modifier.weight(1f)
                ) {
                    Icon(Icons.Filled.SwapVert, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(4.dp))
                    Text("Flip", fontSize = 13.sp)
                }

                Button(
                    onClick = { vm.triggerEngineMoveNow() },
                    colors = ButtonDefaults.buttonColors(
                        containerColor = if (state.isThinking) Color(0xFFC62828) else AccentGreen,
                        contentColor = Color(0xFF161512)
                    ),
                    modifier = Modifier.weight(1.15f)
                ) {
                    Icon(
                        if (state.isThinking) Icons.Filled.Stop else Icons.Filled.PlayArrow,
                        contentDescription = null,
                        modifier = Modifier.size(18.dp)
                    )
                    Spacer(Modifier.width(4.dp))
                    Text(if (state.isThinking) "Stop" else "Move", fontWeight = FontWeight.Bold, fontSize = 13.sp)
                }
            }
        }
    }

    if (state.pendingPromotion != null) {
        PromotionDialog(
            isWhite = SquareUtils.isWhiteToMove(state.currentFen),
            onSelect = vm::completePromotion,
            onDismiss = vm::cancelPromotion
        )
    }

    if (showFenDialog) {
        FenInputDialog(
            currentFen = state.currentFen,
            onConfirm = { fen ->
                if (vm.loadFen(fen)) {
                    showFenDialog = false
                } else {
                    Toast.makeText(context, "Invalid FEN string", Toast.LENGTH_SHORT).show()
                }
            },
            onDismiss = { showFenDialog = false }
        )
    }

    if (showSettings) {
        ModalBottomSheet(
            onDismissRequest = { showSettings = false },
            containerColor = CardDark
        ) {
            SettingsSheetContent(
                state = state,
                onApply = { side, mode, nodes, movetime, baseMs, incMs, cfg ->
                    vm.updateSearchSettings(side, mode, nodes, movetime, baseMs, incMs, cfg)
                    showSettings = false
                },
                onDownloadTb = vm::downloadFivePieceSyzygy
            )
        }
    }
}

@Composable
private fun AnalysisQuickControlsBar(
    isAnalysisMode: Boolean,
    analysisEnabled: Boolean,
    numLines: Int,
    onToggleAnalysisEngine: (Boolean) -> Unit,
    onSelectNumLines: (Int) -> Unit
) {
    Surface(
        color = CardDark,
        shape = RoundedCornerShape(8.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 3.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    text = if (isAnalysisMode) "Analysis" else "Analyze",
                    color = if (analysisEnabled) AccentGreen else TextPrimary,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.SemiBold
                )
                Spacer(Modifier.width(6.dp))
                Switch(
                    checked = analysisEnabled,
                    onCheckedChange = onToggleAnalysisEngine,
                    modifier = Modifier.height(24.dp),
                    colors = SwitchDefaults.colors(
                        checkedThumbColor = BgDark,
                        checkedTrackColor = AccentGreen
                    )
                )
            }

            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                Text("Lines:", color = TextMuted, fontSize = 11.sp)
                for (n in 1..5) {
                    val selected = (numLines == n)
                    Box(
                        modifier = Modifier
                            .size(22.dp)
                            .clip(RoundedCornerShape(5.dp))
                            .background(if (selected) AccentGreen else Color(0xFF383531))
                            .clickable { onSelectNumLines(n) },
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = n.toString(),
                            color = if (selected) BgDark else TextPrimary,
                            fontSize = 11.sp,
                            fontWeight = FontWeight.Bold
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun MultiPvPanel(
    lines: List<EnginePvLine>,
    onPlayFirstMove: (String) -> Unit
) {
    val badgeColors = listOf(
        Color(0xFF81B64C),
        Color(0xFF4EA8DE),
        Color(0xFFF4A261),
        Color(0xFFB388EB),
        Color(0xFF4DB6AC)
    )
    Surface(
        color = CardDark,
        shape = RoundedCornerShape(8.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp)
        ) {
            lines.forEachIndexed { idx, line ->
                val badgeColor = badgeColors[idx.coerceIn(0, badgeColors.lastIndex)]
                val scoreText = String.format("%+.2f", line.scoreCp / 100.0)
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable(enabled = line.moves.isNotEmpty()) {
                            line.moves.firstOrNull()?.let(onPlayFirstMove)
                        },
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(4.dp))
                            .background(badgeColor)
                            .padding(horizontal = 5.dp, vertical = 1.dp)
                    ) {
                        Text(
                            text = scoreText,
                            color = BgDark,
                            fontFamily = FontFamily.Monospace,
                            fontWeight = FontWeight.Bold,
                            fontSize = 10.sp
                        )
                    }
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = line.moves.take(8).joinToString(" "),
                        color = TextPrimary,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 11.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.weight(1f)
                    )
                }
            }
        }
    }
}

@Composable
private fun StatusAndTelemetryBar(state: GameUiState) {
    Surface(
        color = CardDark,
        shape = RoundedCornerShape(8.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            val statusLabel = when (state.gameStatus) {
                "ONGOING" -> if (state.inCheck) "Check!" else "${state.playerSide.label} • ${state.searchMode.label}"
                else -> state.gameStatus.replace('_', ' ')
            }
            Text(
                text = statusLabel,
                color = if (state.gameStatus != "ONGOING" || state.inCheck) AccentGreen else TextPrimary,
                fontSize = 12.sp,
                fontWeight = FontWeight.SemiBold
            )

            val info = state.telemetry
            val stats = when {
                state.fromSyzygy -> "Syzygy TB Hit"
                info != null -> "d${info.depth}/${info.seldepth} • ${info.nodes}n • ${info.nps} nps"
                else -> "batch=${state.engineConfig.batchSize} • lines=${state.engineConfig.multiPv}"
            }
            Text(
                text = stats,
                color = TextMuted,
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace
            )
        }
    }
}

@Composable
private fun PlayerBar(
    name: String,
    timeMs: Long,
    showClock: Boolean,
    isTurn: Boolean,
    isThinking: Boolean
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 1.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(
                modifier = Modifier
                    .size(9.dp)
                    .clip(RoundedCornerShape(50))
                    .background(if (isTurn) AccentGreen else Color(0xFF44413C))
            )
            Spacer(Modifier.width(8.dp))
            Text(name, color = TextPrimary, fontSize = 13.sp, fontWeight = FontWeight.Medium)
            if (isThinking) {
                Spacer(Modifier.width(8.dp))
                Text("thinking...", color = AccentGreen, fontSize = 11.sp)
            }
        }

        if (showClock) {
            val totalSec = (timeMs / 1000L).coerceAtLeast(0L)
            val mins = totalSec / 60L
            val secs = totalSec % 60L
            Surface(
                color = if (isTurn) Color(0xFF36332E) else CardDark,
                shape = RoundedCornerShape(6.dp)
            ) {
                Text(
                    text = String.format("%02d:%02d", mins, secs),
                    color = if (isTurn) AccentGreen else TextMuted,
                    fontFamily = FontFamily.Monospace,
                    fontWeight = FontWeight.Bold,
                    fontSize = 13.sp,
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp)
                )
            }
        }
    }
}

@Composable
private fun MoveHistoryStrip(moves: List<MoveRecord>) {
    val scroll = rememberScrollState()
    LaunchedEffect(moves.size) {
        scroll.animateScrollTo(scroll.maxValue)
    }
    Surface(
        color = CardDark,
        shape = RoundedCornerShape(8.dp),
        modifier = Modifier
            .fillMaxWidth()
            .height(30.dp)
    ) {
        Row(
            modifier = Modifier
                .fillMaxSize()
                .horizontalScroll(scroll)
                .padding(horizontal = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            if (moves.isEmpty()) {
                Text("Tap or drag a piece to start", color = TextMuted, fontSize = 12.sp)
            } else {
                moves.forEach { rec ->
                    val prefix = if (rec.ply % 2 == 1) "${(rec.ply + 1) / 2}." else ""
                    Text(
                        text = "$prefix${rec.uci}",
                        color = if (rec == moves.last()) AccentGreen else TextPrimary,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 12.sp
                    )
                }
            }
        }
    }
}

@Composable
private fun FenInputDialog(
    currentFen: String,
    onConfirm: (String) -> Unit,
    onDismiss: () -> Unit
) {
    var text by remember { mutableStateOf(currentFen) }
    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = CardDark,
        title = { Text("Load FEN Position", color = TextPrimary) },
        text = {
            OutlinedTextField(
                value = text,
                onValueChange = { text = it },
                singleLine = false,
                colors = OutlinedTextFieldDefaults.colors(
                    focusedTextColor = TextPrimary,
                    unfocusedTextColor = TextPrimary,
                    focusedBorderColor = AccentGreen
                )
            )
        },
        confirmButton = {
            TextButton(onClick = { onConfirm(text) }) {
                Text("Load", color = AccentGreen)
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text("Cancel", color = TextMuted)
            }
        }
    )
}

@Composable
private fun SettingsSheetContent(
    state: GameUiState,
    onApply: (PlayerSide, SearchMode, Long, Long, Long, Long, EngineConfig) -> Unit,
    onDownloadTb: () -> Unit
) {
    var side by remember { mutableStateOf(state.playerSide) }
    var mode by remember { mutableStateOf(state.searchMode) }
    var nodes by remember { mutableFloatStateOf(state.targetNodes.toFloat()) }
    var moveSec by remember { mutableFloatStateOf(state.moveTimeMs / 1000f) }
    var baseMin by remember { mutableFloatStateOf(state.baseTimeMs / 60_000f) }
    var incSec by remember { mutableFloatStateOf(state.incrementMs / 1000f) }
    var batchSize by remember { mutableFloatStateOf(state.engineConfig.batchSize.toFloat()) }
    var multiPv by remember { mutableFloatStateOf(state.engineConfig.multiPv.toFloat()) }
    var cPuct by remember { mutableFloatStateOf(state.engineConfig.cPuct) }
    var reuseTree by remember { mutableStateOf(state.engineConfig.reuseTree) }
    var useSyzygy by remember { mutableStateOf(state.engineConfig.useSyzygy) }

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 18.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text("Engine & Game Settings", color = TextPrimary, fontSize = 18.sp, fontWeight = FontWeight.Bold)

        Text("Side", color = TextMuted, fontSize = 12.sp)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            PlayerSide.entries.forEach { entry ->
                FilterChip(
                    selected = side == entry,
                    onClick = { side = entry },
                    label = { Text(entry.label, fontSize = 12.sp) }
                )
            }
        }

        Text("Budget Mode", color = TextMuted, fontSize = 12.sp)
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            SearchMode.entries.forEach { entry ->
                FilterChip(
                    selected = mode == entry,
                    onClick = { mode = entry },
                    label = { Text(entry.label, fontSize = 11.sp) }
                )
            }
        }

        when (mode) {
            SearchMode.NODES -> {
                Text("Simulations per Move: ${nodes.roundToInt()}", color = TextPrimary, fontSize = 13.sp)
                Slider(value = nodes, onValueChange = { nodes = it }, valueRange = 100f..3200f, steps = 30)
            }
            SearchMode.MOVETIME -> {
                Text("Move Time: ${String.format("%.1f", moveSec)} s", color = TextPrimary, fontSize = 13.sp)
                Slider(value = moveSec, onValueChange = { moveSec = it }, valueRange = 0.2f..10.0f)
            }
            SearchMode.CLOCK -> {
                Text("Clock: ${baseMin.roundToInt()} min + ${incSec.roundToInt()} sec", color = TextPrimary, fontSize = 13.sp)
                Slider(value = baseMin, onValueChange = { baseMin = it }, valueRange = 1f..30f, steps = 28)
                Slider(value = incSec, onValueChange = { incSec = it }, valueRange = 0f..15f, steps = 14)
            }
            SearchMode.ANALYSIS -> {
                Text("Infinite analysis until toggled off or Move tapped", color = TextMuted, fontSize = 12.sp)
            }
        }

        Text("Principal Variation Lines: ${multiPv.roundToInt()} (1–5)", color = TextPrimary, fontSize = 13.sp)
        Slider(value = multiPv, onValueChange = { multiPv = it }, valueRange = 1f..5f, steps = 3)

        Text("XNNPACK Batch Size: ${batchSize.roundToInt()} (max 15)", color = TextPrimary, fontSize = 13.sp)
        Slider(value = batchSize, onValueChange = { batchSize = it }, valueRange = 1f..15f, steps = 13)

        Text("Exploration c_puct: ${String.format("%.2f", cPuct)}", color = TextPrimary, fontSize = 13.sp)
        Slider(value = cPuct, onValueChange = { cPuct = it }, valueRange = 0.5f..3.0f)

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text("Reuse MCTS Tree", color = TextPrimary, fontSize = 14.sp)
            Switch(checked = reuseTree, onCheckedChange = { reuseTree = it })
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text("Syzygy Tablebases (${state.syzygyFileCount} files)", color = TextPrimary, fontSize = 14.sp)
            Switch(checked = useSyzygy, onCheckedChange = { useSyzygy = it })
        }

        OutlinedButton(
            onClick = onDownloadTb,
            modifier = Modifier.fillMaxWidth()
        ) {
            Icon(Icons.Filled.CloudDownload, contentDescription = null, modifier = Modifier.size(18.dp))
            Spacer(Modifier.width(8.dp))
            Text(state.tbDownloadProgress ?: "Download 5-Piece Syzygy Tables (~984 MB)", fontSize = 12.sp)
        }

        Button(
            onClick = {
                onApply(
                    side,
                    mode,
                    nodes.roundToInt().toLong(),
                    (moveSec * 1000f).roundToInt().toLong(),
                    (baseMin.roundToInt() * 60_000L),
                    (incSec.roundToInt() * 1000L),
                    EngineConfig(
                        cPuct = cPuct,
                        batchSize = batchSize.roundToInt().coerceIn(1, 15),
                        reuseTree = reuseTree,
                        useSyzygy = useSyzygy,
                        multiPv = multiPv.roundToInt().coerceIn(1, 5)
                    )
                )
            },
            colors = ButtonDefaults.buttonColors(containerColor = AccentGreen, contentColor = BgDark),
            modifier = Modifier.fillMaxWidth()
        ) {
            Text("Apply Settings", fontWeight = FontWeight.Bold)
        }
        Spacer(Modifier.height(16.dp))
    }
}
