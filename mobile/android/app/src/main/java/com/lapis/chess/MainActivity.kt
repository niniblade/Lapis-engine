package com.lapis.chess

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import com.lapis.chess.engine.AssetExtractor
import com.lapis.chess.engine.LapisEngine

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            var status by remember { mutableStateOf("Initializing Lapis Engine...") }
            var ready by remember { mutableStateOf(false) }

            LaunchedEffect(Unit) {
                val assets = AssetExtractor.ensureExtracted(applicationContext)
                val engine = LapisEngine(assets.modelPath, assets.syzygyDir)
                val moves = engine.legalMoves("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
                status = "Lapis Core Ready (${moves.size} legal opening moves)"
                ready = true
                engine.close()
            }

            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color(0xFF161512)),
                contentAlignment = Alignment.Center
            ) {
                if (!ready) {
                    CircularProgressIndicator(color = Color(0xFF81B64C))
                } else {
                    Text(text = status, color = Color.White)
                }
            }
        }
    }
}
