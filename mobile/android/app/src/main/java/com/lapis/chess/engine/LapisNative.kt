package com.lapis.chess.engine

object LapisNative {
    init {
        System.loadLibrary("lapis_jni")
    }

    interface InfoListener {
        fun onSearchInfo(
            depth: Int,
            seldepth: Int,
            nodes: Long,
            nps: Long,
            timeMs: Long,
            scoreCp: Int,
            isMate: Boolean,
            mateIn: Int,
            tbhits: Long,
            pv: String,
            multiPv: String
        )
    }

    @JvmStatic
    external fun nativeCreateEngine(
        evaluatorCallback: ExecuTorchEvaluatorBridge,
        syzygyPath: String,
        cPuct: Float,
        batchSize: Int,
        reuseTree: Boolean,
        useSyzygy: Boolean,
        multiPv: Int
    ): Long

    @JvmStatic
    external fun nativeDestroyEngine(handle: Long)

    @JvmStatic
    external fun nativeUpdateConfig(
        handle: Long,
        cPuct: Float,
        batchSize: Int,
        reuseTree: Boolean,
        useSyzygy: Boolean,
        multiPv: Int
    )

    @JvmStatic
    external fun nativeSetSyzygyPath(handle: Long, syzygyPath: String): Boolean

    @JvmStatic
    external fun nativeClearTree(handle: Long)

    @JvmStatic
    external fun nativeStopSearch(handle: Long)

    @JvmStatic
    external fun nativeSearch(
        handle: Long,
        fen: String,
        historyHashes: LongArray,
        nodes: Long,
        movetimeMs: Long,
        wtimeMs: Long,
        btimeMs: Long,
        wincMs: Long,
        bincMs: Long,
        movestogo: Int,
        infinite: Boolean,
        infoListener: InfoListener?
    ): Array<String>

    @JvmStatic
    external fun nativeLegalMoves(fen: String): Array<String>

    @JvmStatic
    external fun nativeApplyMove(fen: String, uciMove: String): Array<String>
}
