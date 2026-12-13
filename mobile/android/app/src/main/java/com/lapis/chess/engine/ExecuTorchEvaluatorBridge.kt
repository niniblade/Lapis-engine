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
    private var rawInBytes: ByteBuffer? = null
    private var rawPolBytes: ByteBuffer? = null
    private var rawValBytes: ByteBuffer? = null

    private val inSlices = arrayOfNulls<FloatBuffer>(MAX_BATCH_SIZE + 1)
    private val polSlices = arrayOfNulls<FloatBuffer>(MAX_BATCH_SIZE + 1)
    private val valSlices = arrayOfNulls<FloatBuffer>(MAX_BATCH_SIZE + 1)
    private var loggedErrorOnce = false

    init {
        module = Module.load(modelPath, Module.LOAD_MODE_MMAP_USE_MLOCK_IGNORE_ERRORS)
        module?.loadMethod("forward")
        Log.i(TAG, "Loaded ExecuTorch XNNPACK model from $modelPath")
    }

    // Called once from C++ JniCallbackEvaluator constructor with direct native ByteBuffers
    @Suppress("unused")
    fun bindBuffers(inBytes: ByteBuffer, policyBytes: ByteBuffer, valueBytes: ByteBuffer) {
        rawInBytes = inBytes.order(ByteOrder.nativeOrder())
        rawPolBytes = policyBytes.order(ByteOrder.nativeOrder())
        rawValBytes = valueBytes.order(ByteOrder.nativeOrder())

        for (b in 1..MAX_BATCH_SIZE) {
            inSlices[b] = sliceFloatBuffer(inBytes, 0, b * INPUT_SIZE)
            polSlices[b] = sliceFloatBuffer(policyBytes, 0, b * NUM_ACTIONS)
            valSlices[b] = sliceFloatBuffer(valueBytes, 0, b)
        }
    }

    private fun sliceFloatBuffer(src: ByteBuffer, floatOffset: Int, floatCount: Int): FloatBuffer {
        val dup = src.duplicate().order(ByteOrder.nativeOrder())
        dup.position(floatOffset * 4)
        dup.limit((floatOffset + floatCount) * 4)
        return dup.slice().order(ByteOrder.nativeOrder()).asFloatBuffer()
    }

    // Called from C++ MCTS worker thread; batchSize is guaranteed in [1, 15]
    @Suppress("unused")
    fun evaluateBatch(batchSize: Int): Boolean {
        val mod = module ?: return false
        val b = batchSize.coerceIn(1, MAX_BATCH_SIZE)
        val inBuf = inSlices[b] ?: return false
        val polBuf = polSlices[b] ?: return false
        val valBuf = valSlices[b] ?: return false

        if (runForwardSlice(mod, b, inBuf, polBuf, valBuf)) {
            return true
        }

        // Fallback: if .pte was exported with static batch=1, evaluate item-by-item
        if (b > 1) {
            val inRaw = rawInBytes ?: return false
            val polRaw = rawPolBytes ?: return false
            val valRaw = rawValBytes ?: return false
            for (i in 0 until b) {
                val singleIn = sliceFloatBuffer(inRaw, i * INPUT_SIZE, INPUT_SIZE)
                val singlePol = sliceFloatBuffer(polRaw, i * NUM_ACTIONS, NUM_ACTIONS)
                val singleVal = sliceFloatBuffer(valRaw, i, 1)
                if (!runForwardSlice(mod, 1, singleIn, singlePol, singleVal)) {
                    return false
                }
            }
            return true
        }
        return false
    }

    private fun runForwardSlice(
        mod: Module,
        b: Int,
        inBuf: FloatBuffer,
        polBuf: FloatBuffer,
        valBuf: FloatBuffer
    ): Boolean {
        return try {
            inBuf.rewind()
            val inputTensor = Tensor.fromBlob(
                inBuf,
                longArrayOf(b.toLong(), INPUT_PLANES.toLong(), 8L, 8L)
            )
            val outputs = mod.forward(EValue.from(inputTensor))
            if (outputs.size < 2) return false

            val polTensor = outputs[0].toTensor()
            val valTensor = outputs[1].toTensor()

            polBuf.rewind()
            val polArr = polTensor.dataAsFloatArray
            polBuf.put(polArr, 0, b * NUM_ACTIONS)

            valBuf.rewind()
            val valArr = valTensor.dataAsFloatArray
            valBuf.put(valArr, 0, b)
            true
        } catch (t: Throwable) {
            if (!loggedErrorOnce) {
                loggedErrorOnce = true
                Log.e(TAG, "ExecuTorch forward failed (batch=$b): ${t.message}", t)
            }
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
