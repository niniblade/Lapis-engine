package com.lapis.chess.engine

import android.util.Log
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

class ExecuTorchEvaluatorBridge(modelPath: String) : AutoCloseable {

    companion object {
        private const val TAG = "LapisExecuTorch"
        const val MAX_BATCH_SIZE = 15
        const val INPUT_PLANES = 18
        const val BOARD_SQUARES = 64
        const val INPUT_SIZE = INPUT_PLANES * BOARD_SQUARES // 1152
        const val NUM_ACTIONS = 4162
    }

    private var module: Module? = null
    private var inputFloatBuffer: FloatBuffer? = null
    private var policyFloatBuffer: FloatBuffer? = null
    private var valueFloatBuffer: FloatBuffer? = null

    init {
        module = Module.load(modelPath, Module.LOAD_MODE_MMAP_USE_MLOCK_IGNORE_ERRORS)
        module?.loadMethod("forward")
        Log.i(TAG, "Loaded ExecuTorch XNNPACK model from $modelPath")
    }

    // Called once from C++ JniCallbackEvaluator constructor with direct native ByteBuffers
    @Suppress("unused")
    fun bindBuffers(inBytes: ByteBuffer, policyBytes: ByteBuffer, valueBytes: ByteBuffer) {
        inputFloatBuffer = inBytes.order(ByteOrder.nativeOrder()).asFloatBuffer()
        policyFloatBuffer = policyBytes.order(ByteOrder.nativeOrder()).asFloatBuffer()
        valueFloatBuffer = valueBytes.order(ByteOrder.nativeOrder()).asFloatBuffer()
    }

    // Called from C++ MCTS worker thread; batchSize is guaranteed in [1, 15]
    @Suppress("unused")
    fun evaluateBatch(batchSize: Int): Boolean {
        val mod = module ?: return false
        val inBuf = inputFloatBuffer ?: return false
        val polBuf = policyFloatBuffer ?: return false
        val valBuf = valueFloatBuffer ?: return false

        val b = batchSize.coerceIn(1, MAX_BATCH_SIZE)
        return try {
            inBuf.position(0)
            inBuf.limit(b * INPUT_SIZE)

            val inputTensor = Tensor.fromBlob(
                inBuf,
                longArrayOf(b.toLong(), INPUT_PLANES.toLong(), 8L, 8L)
            )
            val outputs = mod.forward(EValue.from(inputTensor))
            if (outputs.size < 2) return false

            polBuf.position(0)
            polBuf.limit(b * NUM_ACTIONS)
            outputs[0].toTensor().copyDataInto(polBuf)

            valBuf.position(0)
            valBuf.limit(b)
            outputs[1].toTensor().copyDataInto(valBuf)
            true
        } catch (t: Throwable) {
            Log.e(TAG, "ExecuTorch forward failed (batch=$b): ${t.message}", t)
            false
        }
    }

    override fun close() {
        try {
            module?.destroy()
        } catch (_: Throwable) {
        }
        module = null
    }
}
