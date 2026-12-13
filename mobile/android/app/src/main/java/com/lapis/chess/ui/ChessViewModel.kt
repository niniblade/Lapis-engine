package com.lapis.chess.ui

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.lapis.chess.data.SyzygyDownloader
import com.lapis.chess.engine.AssetExtractor
import com.lapis.chess.engine.EngineConfig
import com.lapis.chess.engine.EnginePvLine
import com.lapis.chess.engine.LapisEngine
import com.lapis.chess.engine.SearchParams
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.io.File
import kotlin.math.roundToInt

class ChessViewModel(application: Application) : AndroidViewModel(application) {

    private val _uiState = MutableStateFlow(GameUiState())
    val uiState: StateFlow<GameUiState> = _uiState.asStateFlow()

    private var engine: LapisEngine? = null
    private var searchJob: Job? = null
    private var clockJob: Job? = null
    private var tbJob: Job? = null
    private val historyHashes = mutableListOf<Long>()

    init {
        viewModelScope.launch {
            try {
                val assets = AssetExtractor.ensureExtracted(getApplication())
                val eng = LapisEngine(assets.modelPath, assets.syzygyDir, _uiState.value.engineConfig)
                engine = eng

                launch {
                    eng.telemetry.collect { info ->
                        if (info != null) {
                            val st = _uiState.value
                            val whiteTurn = SquareUtils.isWhiteToMove(st.currentFen)
                            val whiteCp = if (whiteTurn) info.scoreCp else -info.scoreCp
                            val normalizedLines = info.multiPv.map { line ->
                                line.copy(scoreCp = if (whiteTurn) line.scoreCp else -line.scoreCp)
                            }
                            val numLines = st.engineConfig.multiPv.coerceIn(1, 5)
                            val arrows = if (normalizedLines.isNotEmpty()) {
                                normalizedLines.take(numLines).mapNotNull { line ->
                                    line.moves.firstOrNull()?.let { SquareUtils.parseUciMove(it) }
                                }
                            } else {
                                info.pv.take(1).mapNotNull { SquareUtils.parseUciMove(it) }
                            }
                            _uiState.update {
                                it.copy(
                                    telemetry = info,
                                    evalScoreCp = whiteCp,
                                    evalIsMate = info.isMate,
                                    evalMateIn = if (whiteTurn) info.mateIn else -info.mateIn,
                                    multiPvLines = normalizedLines,
                                    pvArrows = arrows
                                )
                            }
                        }
                    }
                }

                val legal = eng.legalMoves(GameUiState.INITIAL_FEN)
                val tbCount = File(assets.syzygyDir).listFiles()?.size ?: 0
                _uiState.update {
                    it.copy(
                        isInitializing = false,
                        legalMoves = legal,
                        syzygyDir = assets.syzygyDir,
                        syzygyFileCount = tbCount
                    )
                }
                startClockTicker()
            } catch (t: Throwable) {
                _uiState.update {
                    it.copy(isInitializing = false, initError = t.message ?: "Failed to initialize engine")
                }
            }
        }
    }

    private fun startClockTicker() {
        clockJob?.cancel()
        clockJob = viewModelScope.launch {
            var lastTick = System.currentTimeMillis()
            while (isActive) {
                delay(100L)
                val now = System.currentTimeMillis()
                val dt = now - lastTick
                lastTick = now

                val st = _uiState.value
                if (st.searchMode != SearchMode.CLOCK || st.gameStatus != "ONGOING" || st.moveHistory.isEmpty()) {
                    continue
                }
                val whiteTurn = SquareUtils.isWhiteToMove(st.currentFen)
                if (whiteTurn) {
                    val next = (st.whiteTimeMs - dt).coerceAtLeast(0L)
                    _uiState.update {
                        it.copy(
                            whiteTimeMs = next,
                            gameStatus = if (next == 0L) "WHITE_FLAGGED" else it.gameStatus
                        )
                    }
                } else {
                    val next = (st.blackTimeMs - dt).coerceAtLeast(0L)
                    _uiState.update {
                        it.copy(
                            blackTimeMs = next,
                            gameStatus = if (next == 0L) "BLACK_FLAGGED" else it.gameStatus
                        )
                    }
                }
            }
        }
    }

    fun onSquareTapped(sq: Int) {
        val st = _uiState.value
        if (st.isInitializing || st.gameStatus != "ONGOING" || st.pendingPromotion != null) return

        val whiteTurn = SquareUtils.isWhiteToMove(st.currentFen)
        if ((st.playerSide == PlayerSide.WHITE && !whiteTurn) ||
            (st.playerSide == PlayerSide.BLACK && whiteTurn)
        ) {
            return
        }

        val selected = st.selectedSquare
        if (selected != null) {
            if (selected == sq) {
                _uiState.update { it.copy(selectedSquare = null) }
                return
            }
            val matching = st.legalMoves.filter { uci ->
                val pair = SquareUtils.parseUciMove(uci)
                pair != null && pair.first == selected && pair.second == sq
            }
            if (matching.isNotEmpty()) {
                if (matching.size > 1 && matching.any { it.length == 5 }) {
                    _uiState.update { it.copy(pendingPromotion = selected to sq) }
                } else {
                    playUserMove(matching.first())
                }
                return
            }
        }

        val pieces = SquareUtils.parseBoardPieces(st.currentFen)
        val piece = pieces[sq]
        val isOwnPiece = if (whiteTurn) piece.isUpperCase() else piece.isLowerCase()
        _uiState.update {
            it.copy(selectedSquare = if (isOwnPiece) sq else null)
        }
    }

    fun onPieceDragged(fromSq: Int, toSq: Int) {
        val st = _uiState.value
        if (st.isInitializing || st.gameStatus != "ONGOING" || fromSq == toSq) return
        val matching = st.legalMoves.filter { uci ->
            val pair = SquareUtils.parseUciMove(uci)
            pair != null && pair.first == fromSq && pair.second == toSq
        }
        if (matching.isNotEmpty()) {
            if (matching.size > 1 && matching.any { it.length == 5 }) {
                _uiState.update { it.copy(selectedSquare = fromSq, pendingPromotion = fromSq to toSq) }
            } else {
                playUserMove(matching.first())
            }
        } else {
            _uiState.update { it.copy(selectedSquare = null) }
        }
    }

    fun completePromotion(promoChar: Char) {
        val pending = _uiState.value.pendingPromotion ?: return
        val uci = "${SquareUtils.toUciSquare(pending.first)}${SquareUtils.toUciSquare(pending.second)}${promoChar.lowercaseChar()}"
        _uiState.update { it.copy(pendingPromotion = null) }
        playUserMove(uci)
    }

    fun cancelPromotion() {
        _uiState.update { it.copy(pendingPromotion = null, selectedSquare = null) }
    }

    fun playUserMove(uciMove: String) {
        cancelSearch()
        if (!applyMoveInternal(uciMove)) return
        maybeTriggerEngine()
    }

    private fun applyMoveInternal(uciMove: String): Boolean {
        val eng = engine ?: return false
        val st = _uiState.value
        val piecesBefore = SquareUtils.parseBoardPieces(st.currentFen)
        val parsed = SquareUtils.parseUciMove(uciMove) ?: return false
        val isCapture = piecesBefore[parsed.second] != '.' ||
            (piecesBefore[parsed.first].lowercaseChar() == 'p' && (parsed.first % 8) != (parsed.second % 8))

        val transition = eng.applyMove(st.currentFen, uciMove) ?: return false
        if (transition.irreversible) {
            historyHashes.clear()
        }
        historyHashes.add(transition.zHash)

        val wasWhiteTurn = SquareUtils.isWhiteToMove(st.currentFen)
        val newWhiteTime = if (st.searchMode == SearchMode.CLOCK && wasWhiteTurn && st.moveHistory.isNotEmpty()) {
            st.whiteTimeMs + st.incrementMs
        } else {
            st.whiteTimeMs
        }
        val newBlackTime = if (st.searchMode == SearchMode.CLOCK && !wasWhiteTurn) {
            st.blackTimeMs + st.incrementMs
        } else {
            st.blackTimeMs
        }

        val nextLegal = if (transition.status == "ONGOING") eng.legalMoves(transition.newFen) else emptyList()
        val record = MoveRecord(
            ply = st.moveHistory.size + 1,
            uci = uciMove,
            fenAfter = transition.newFen,
            isCapture = isCapture,
            inCheck = transition.inCheck
        )

        _uiState.update {
            it.copy(
                currentFen = transition.newFen,
                legalMoves = nextLegal,
                selectedSquare = null,
                pendingPromotion = null,
                lastMove = parsed,
                inCheck = transition.inCheck,
                gameStatus = transition.status,
                moveHistory = it.moveHistory + record,
                whiteTimeMs = newWhiteTime,
                blackTimeMs = newBlackTime,
                multiPvLines = emptyList(),
                pvArrows = emptyList()
            )
        }
        return true
    }

    fun setAnalysisEngineEnabled(enabled: Boolean) {
        _uiState.update {
            it.copy(
                playerSide = if (enabled) PlayerSide.ANALYSIS else it.playerSide,
                analysisEngineEnabled = enabled
            )
        }
        if (enabled) {
            launchEngineSearch(playMoveOnComplete = false, forceInfinite = true)
        } else {
            cancelSearch()
        }
    }

    fun setMultiPvCount(lines: Int) {
        val clamped = lines.coerceIn(1, 5)
        val st = _uiState.value
        val updatedCfg = st.engineConfig.copy(multiPv = clamped)
        engine?.updateConfig(updatedCfg)
        _uiState.update { it.copy(engineConfig = updatedCfg) }
        if (st.playerSide == PlayerSide.ANALYSIS && st.analysisEngineEnabled) {
            launchEngineSearch(playMoveOnComplete = false, forceInfinite = true)
        }
    }

    fun triggerEngineMoveNow() {
        val st = _uiState.value
        if (st.isInitializing || st.gameStatus != "ONGOING") return
        if (st.isThinking) {
            if (st.playerSide == PlayerSide.ANALYSIS) {
                setAnalysisEngineEnabled(false)
            } else {
                engine?.stop()
            }
            return
        }
        launchEngineSearch(playMoveOnComplete = true, forceInfinite = false)
    }

    private fun maybeTriggerEngine() {
        val st = _uiState.value
        if (st.gameStatus != "ONGOING") return
        val whiteTurn = SquareUtils.isWhiteToMove(st.currentFen)

        val shouldEnginePlay = when (st.playerSide) {
            PlayerSide.WHITE -> !whiteTurn
            PlayerSide.BLACK -> whiteTurn
            PlayerSide.ANALYSIS -> false
        }

        if (shouldEnginePlay) {
            launchEngineSearch(playMoveOnComplete = true, forceInfinite = false)
        } else if (st.playerSide == PlayerSide.ANALYSIS && st.analysisEngineEnabled) {
            launchEngineSearch(playMoveOnComplete = false, forceInfinite = true)
        }
    }

    private fun launchEngineSearch(playMoveOnComplete: Boolean, forceInfinite: Boolean) {
        val eng = engine ?: return
        val prevJob = searchJob
        engine?.stop()
        prevJob?.cancel()

        val st = _uiState.value
        val params = when {
            forceInfinite || (st.searchMode == SearchMode.ANALYSIS && !playMoveOnComplete) ->
                SearchParams(infinite = true)
            st.searchMode == SearchMode.NODES -> SearchParams(nodes = st.targetNodes)
            st.searchMode == SearchMode.MOVETIME -> SearchParams(movetimeMs = st.moveTimeMs)
            st.searchMode == SearchMode.CLOCK -> SearchParams(
                wtimeMs = st.whiteTimeMs,
                btimeMs = st.blackTimeMs,
                wincMs = st.incrementMs,
                bincMs = st.incrementMs
            )
            else -> SearchParams(nodes = st.targetNodes)
        }

        _uiState.update { it.copy(isThinking = true) }
        val fenSnapshot = st.currentFen
        val hashesSnapshot = historyHashes.toLongArray()

        searchJob = viewModelScope.launch {
            prevJob?.join()
            if (!isActive) return@launch
            _uiState.update { it.copy(isThinking = true) }
            val result = eng.search(fenSnapshot, hashesSnapshot, params)
            if (!isActive) return@launch
            val whiteTurn = SquareUtils.isWhiteToMove(fenSnapshot)
            val whiteValue = if (whiteTurn) result.rootValue else -result.rootValue
            val whiteCp = (whiteValue.coerceIn(-0.999f, 0.999f) * 600f).roundToInt()

            val normalizedLines: List<EnginePvLine> = result.multiPv.map { line ->
                line.copy(scoreCp = if (whiteTurn) line.scoreCp else -line.scoreCp)
            }
            val numLines = _uiState.value.engineConfig.multiPv.coerceIn(1, 5)
            val arrows = if (normalizedLines.isNotEmpty()) {
                normalizedLines.take(numLines).mapNotNull { line ->
                    line.moves.firstOrNull()?.let { SquareUtils.parseUciMove(it) }
                }
            } else {
                result.pv.take(1).mapNotNull { SquareUtils.parseUciMove(it) }
            }

            _uiState.update {
                it.copy(
                    isThinking = false,
                    evalScoreCp = if (result.fromSyzygy) (whiteValue * 999f).roundToInt() else whiteCp,
                    fromSyzygy = result.fromSyzygy,
                    multiPvLines = normalizedLines,
                    pvArrows = arrows
                )
            }

            if (playMoveOnComplete && result.bestMoveUci != "0000" && _uiState.value.currentFen == fenSnapshot) {
                applyMoveInternal(result.bestMoveUci)
            }
        }
    }

    private fun cancelSearch() {
        engine?.stop()
        searchJob?.cancel()
        _uiState.update { it.copy(isThinking = false) }
    }

    fun newGame(side: PlayerSide = _uiState.value.playerSide) {
        cancelSearch()
        val eng = engine ?: return
        eng.clearTree()
        historyHashes.clear()
        val legal = eng.legalMoves(GameUiState.INITIAL_FEN)
        val st = _uiState.value
        _uiState.update {
            it.copy(
                startFen = GameUiState.INITIAL_FEN,
                currentFen = GameUiState.INITIAL_FEN,
                legalMoves = legal,
                selectedSquare = null,
                pendingPromotion = null,
                lastMove = null,
                inCheck = false,
                gameStatus = "ONGOING",
                moveHistory = emptyList(),
                boardFlipped = (side == PlayerSide.BLACK),
                playerSide = side,
                whiteTimeMs = st.baseTimeMs,
                blackTimeMs = st.baseTimeMs,
                evalScoreCp = 0,
                evalIsMate = false,
                fromSyzygy = false,
                telemetry = null,
                multiPvLines = emptyList(),
                pvArrows = emptyList()
            )
        }
        maybeTriggerEngine()
    }

    fun loadFen(rawFen: String): Boolean {
        val eng = engine ?: return false
        val trimmed = rawFen.trim()
        if (trimmed.isEmpty()) return false
        val legal = try {
            eng.legalMoves(trimmed)
        } catch (_: Throwable) {
            return false
        }
        cancelSearch()
        eng.clearTree()
        historyHashes.clear()
        _uiState.update {
            it.copy(
                startFen = trimmed,
                currentFen = trimmed,
                legalMoves = legal,
                selectedSquare = null,
                pendingPromotion = null,
                lastMove = null,
                inCheck = false,
                gameStatus = if (legal.isEmpty()) "GAME_OVER" else "ONGOING",
                moveHistory = emptyList(),
                evalScoreCp = 0,
                evalIsMate = false,
                fromSyzygy = false,
                telemetry = null,
                multiPvLines = emptyList(),
                pvArrows = emptyList()
            )
        }
        maybeTriggerEngine()
        return true
    }

    fun undoMove() {
        val st = _uiState.value
        val eng = engine ?: return
        if (st.moveHistory.isEmpty()) return

        cancelSearch()
        eng.clearTree()
        historyHashes.clear()

        val pliesToDrop = if (st.playerSide != PlayerSide.ANALYSIS && st.moveHistory.size >= 2 && !st.isThinking) 2 else 1
        val targetHistory = st.moveHistory.dropLast(pliesToDrop)

        var fen = st.startFen
        var lastParsed: Pair<Int, Int>? = null
        var inCheck = false
        for (rec in targetHistory) {
            val tr = eng.applyMove(fen, rec.uci) ?: break
            fen = tr.newFen
            inCheck = tr.inCheck
            lastParsed = SquareUtils.parseUciMove(rec.uci)
            if (tr.irreversible) historyHashes.clear()
            historyHashes.add(tr.zHash)
        }

        val legal = eng.legalMoves(fen)
        _uiState.update {
            it.copy(
                currentFen = fen,
                legalMoves = legal,
                selectedSquare = null,
                pendingPromotion = null,
                lastMove = lastParsed,
                inCheck = inCheck,
                gameStatus = "ONGOING",
                moveHistory = targetHistory,
                multiPvLines = emptyList(),
                pvArrows = emptyList()
            )
        }
        if (st.playerSide == PlayerSide.ANALYSIS && st.analysisEngineEnabled) {
            launchEngineSearch(playMoveOnComplete = false, forceInfinite = true)
        }
    }

    fun toggleFlipBoard() {
        _uiState.update { it.copy(boardFlipped = !it.boardFlipped) }
    }

    fun updateSearchSettings(
        playerSide: PlayerSide,
        searchMode: SearchMode,
        targetNodes: Long,
        moveTimeMs: Long,
        baseTimeMs: Long,
        incrementMs: Long,
        engineConfig: EngineConfig
    ) {
        val clampedCfg = engineConfig.copy(
            batchSize = engineConfig.batchSize.coerceIn(1, 15),
            multiPv = engineConfig.multiPv.coerceIn(1, 5)
        )
        engine?.updateConfig(clampedCfg)
        val clockResetNeeded = (_uiState.value.baseTimeMs != baseTimeMs || _uiState.value.incrementMs != incrementMs)
        val autoEnableAnalysis = (playerSide == PlayerSide.ANALYSIS && _uiState.value.playerSide != PlayerSide.ANALYSIS)
        _uiState.update {
            it.copy(
                playerSide = playerSide,
                analysisEngineEnabled = if (playerSide != PlayerSide.ANALYSIS) false else (it.analysisEngineEnabled || autoEnableAnalysis),
                searchMode = searchMode,
                targetNodes = targetNodes,
                moveTimeMs = moveTimeMs,
                baseTimeMs = baseTimeMs,
                incrementMs = incrementMs,
                whiteTimeMs = if (clockResetNeeded) baseTimeMs else it.whiteTimeMs,
                blackTimeMs = if (clockResetNeeded) baseTimeMs else it.blackTimeMs,
                engineConfig = clampedCfg
            )
        }
        if (playerSide != PlayerSide.ANALYSIS) {
            cancelSearch()
        }
        maybeTriggerEngine()
    }

    fun downloadFivePieceSyzygy() {
        val dir = _uiState.value.syzygyDir
        if (dir.isEmpty() || tbJob?.isActive == true) return
        tbJob = viewModelScope.launch {
            SyzygyDownloader.downloadFivePieceTables(File(dir)) { status ->
                _uiState.update { it.copy(tbDownloadProgress = status) }
            }
            engine?.setSyzygyPath(dir)
            val count = File(dir).listFiles()?.size ?: 0
            _uiState.update {
                it.copy(
                    syzygyFileCount = count,
                    tbDownloadProgress = "5-piece Syzygy tables active ($count files)"
                )
            }
        }
    }

    override fun onCleared() {
        cancelSearch()
        clockJob?.cancel()
        tbJob?.cancel()
        engine?.close()
        engine = null
        super.onCleared()
    }
}
