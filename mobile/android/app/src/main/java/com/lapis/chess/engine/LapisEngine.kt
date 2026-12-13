package com.lapis.chess.engine

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext

data class EngineConfig(
    val cPuct: Float = 1.5f,
    val batchSize: Int = 8,
    val reuseTree: Boolean = true,
    val useSyzygy: Boolean = true
)

data class SearchParams(
    val nodes: Long = 800L,
    val movetimeMs: Long = 0L,
    val wtimeMs: Long = 0L,
    val btimeMs: Long = 0L,
    val wincMs: Long = 0L,
    val bincMs: Long = 0L,
    val movestogo: Int = 0,
    val infinite: Boolean = false
)

data class LiveSearchTelemetry(
    val depth: Int = 0,
    val seldepth: Int = 0,
    val nodes: Long = 0,
    val nps: Long = 0,
    val timeMs: Long = 0,
    val scoreCp: Int = 0,
    val isMate: Boolean = false,
    val mateIn: Int = 0,
    val tbhits: Long = 0,
    val pv: List<String> = emptyList()
)

data class EngineMoveResult(
    val bestMoveUci: String,
    val rootValue: Float,
    val nodes: Long,
    val tbhits: Long,
    val fromSyzygy: Boolean,
    val pv: List<String>
)

data class MoveTransition(
    val newFen: String,
    val status: String,
    val inCheck: Boolean,
    val irreversible: Boolean,
    val zHash: Long
)

class LapisEngine(
    modelPath: String,
    syzygyPath: String,
    initialConfig: EngineConfig = EngineConfig()
) : AutoCloseable {

    private val bridge = ExecuTorchEvaluatorBridge(modelPath)
    private var handle: Long = LapisNative.nativeCreateEngine(
        evaluatorCallback = bridge,
        syzygyPath = syzygyPath,
        cPuct = initialConfig.cPuct,
        batchSize = initialConfig.batchSize.coerceIn(1, 15),
        reuseTree = initialConfig.reuseTree,
        useSyzygy = initialConfig.useSyzygy
    )

    private val _telemetry = MutableStateFlow<LiveSearchTelemetry?>(null)
    val telemetry: StateFlow<LiveSearchTelemetry?> = _telemetry.asStateFlow()

    fun updateConfig(config: EngineConfig) {
        if (handle != 0L) {
            LapisNative.nativeUpdateConfig(
                handle,
                config.cPuct,
                config.batchSize.coerceIn(1, 15),
                config.reuseTree,
                config.useSyzygy
            )
        }
    }

    fun setSyzygyPath(path: String): Boolean {
        return if (handle != 0L) LapisNative.nativeSetSyzygyPath(handle, path) else false
    }

    fun clearTree() {
        if (handle != 0L) LapisNative.nativeClearTree(handle)
        _telemetry.value = null
    }

    fun stop() {
        if (handle != 0L) LapisNative.nativeStopSearch(handle)
    }

    fun legalMoves(fen: String): List<String> = LapisNative.nativeLegalMoves(fen).toList()

    fun applyMove(fen: String, uciMove: String): MoveTransition? {
        val raw = LapisNative.nativeApplyMove(fen, uciMove)
        if (raw.size < 5) return null
        return MoveTransition(
            newFen = raw[0],
            status = raw[1],
            inCheck = raw[2] == "1",
            irreversible = raw[3] == "1",
            zHash = raw[4].toLongOrNull() ?: 0L
        )
    }

    suspend fun search(
        fen: String,
        historyHashes: LongArray,
        params: SearchParams
    ): EngineMoveResult = withContext(Dispatchers.Default) {
        val raw = LapisNative.nativeSearch(
            handle = handle,
            fen = fen,
            historyHashes = historyHashes,
            nodes = params.nodes,
            movetimeMs = params.movetimeMs,
            wtimeMs = params.wtimeMs,
            btimeMs = params.btimeMs,
            wincMs = params.wincMs,
            bincMs = params.bincMs,
            movestogo = params.movestogo,
            infinite = params.infinite,
            infoListener = object : LapisNative.InfoListener {
                override fun onSearchInfo(
                    depth: Int,
                    seldepth: Int,
                    nodes: Long,
                    nps: Long,
                    timeMs: Long,
                    scoreCp: Int,
                    isMate: Boolean,
                    mateIn: Int,
                    tbhits: Long,
                    pv: String
                ) {
                    _telemetry.value = LiveSearchTelemetry(
                        depth = depth,
                        seldepth = seldepth,
                        nodes = nodes,
                        nps = nps,
                        timeMs = timeMs,
                        scoreCp = scoreCp,
                        isMate = isMate,
                        mateIn = mateIn,
                        tbhits = tbhits,
                        pv = if (pv.isBlank()) emptyList() else pv.split(' ')
                    )
                }
            }
        )

        if (raw.size < 6) {
            EngineMoveResult("0000", 0f, 0L, 0L, false, emptyList())
        } else {
            EngineMoveResult(
                bestMoveUci = raw[0],
                rootValue = raw[1].toFloatOrNull() ?: 0f,
                nodes = raw[2].toLongOrNull() ?: 0L,
                tbhits = raw[3].toLongOrNull() ?: 0L,
                fromSyzygy = raw[4] == "1",
                pv = if (raw[5].isBlank()) emptyList() else raw[5].split(' ')
            )
        }
    }

    override fun close() {
        if (handle != 0L) {
            LapisNative.nativeDestroyEngine(handle)
            handle = 0L
        }
        bridge.close()
    }
}
