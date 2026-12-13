package com.lapis.chess.engine

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

data class ExtractedAssets(
    val modelPath: String,
    val syzygyDir: String
)

object AssetExtractor {
    private const val ASSET_VERSION = "v1.0.0"

    suspend fun ensureExtracted(context: Context): ExtractedAssets = withContext(Dispatchers.IO) {
        val baseDir = File(context.filesDir, "lapis_runtime")
        val modelDir = File(baseDir, "model")
        val syzygyDir = File(baseDir, "syzygy")
        val stampFile = File(baseDir, ".extracted_$ASSET_VERSION")

        val modelFile = File(modelDir, "lapis_xnnpack.pte")
        if (stampFile.exists() && modelFile.exists()) {
            return@withContext ExtractedAssets(
                modelPath = modelFile.absolutePath,
                syzygyDir = syzygyDir.absolutePath
            )
        }

        modelDir.mkdirs()
        syzygyDir.mkdirs()

        copyAssetFile(context, "model/lapis_xnnpack.pte", modelFile)

        val tbFiles = context.assets.list("syzygy").orEmpty()
        for (name in tbFiles) {
            if (name.endsWith(".rtbw") || name.endsWith(".rtbz")) {
                copyAssetFile(context, "syzygy/$name", File(syzygyDir, name))
            }
        }

        stampFile.writeText(ASSET_VERSION)
        ExtractedAssets(
            modelPath = modelFile.absolutePath,
            syzygyDir = syzygyDir.absolutePath
        )
    }

    private fun copyAssetFile(context: Context, assetPath: String, dest: File) {
        val tmp = File(dest.parentFile, "${dest.name}.tmp")
        context.assets.open(assetPath).use { input ->
            FileOutputStream(tmp).use { output ->
                input.copyTo(output, bufferSize = 65536)
            }
        }
        if (dest.exists()) dest.delete()
        tmp.renameTo(dest)
    }
}
