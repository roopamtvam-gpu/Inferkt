/*
 * Copyright (C) 2025, Send24.
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including the rights to use, copy, modify,
 * merge, publish, distribute, sublicense, and/or sell copies of the Software, and
 * to permit persons to whom the Software is furnished to do so, subject to the
 * following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
 * SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

package com.dilivva.inferkt.android

import android.content.Context
import android.net.Uri
import android.os.Handler
import android.os.Looper
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.dilivva.inferkt.GenerationEvent
import com.dilivva.inferkt.ModelSettings
import com.dilivva.inferkt.setGlobalThinkingMode
import com.dilivva.inferkt.SamplingSettings
import com.dilivva.inferkt.createInference
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.util.concurrent.Executors
import kotlin.concurrent.thread
import kotlin.uuid.ExperimentalUuidApi
import kotlin.uuid.Uuid

class ChatViewModel: ViewModel() {
    private val inference =  createInference()
    private var modelPath = ""
    var userMessage by mutableStateOf("")
    var isThinkingEnabled by mutableStateOf(true)
    var isLoading by  mutableStateOf(false)
        private set
    var isLoaded by  mutableStateOf(false)
        private set
    var isGenerating by  mutableStateOf(false)
        private set
    var messages by mutableStateOf(listOf<ChatMessage>())
        private set

    private val dispatcher: CoroutineDispatcher = Executors.newSingleThreadExecutor {
        thread(start = false, name = "") {
            it.run()
        }.apply {
            uncaughtExceptionHandler = Thread.UncaughtExceptionHandler { _, exception: Throwable ->
                println("Unhandled exception: ${exception.message}")
            }
        }
    }.asCoroutineDispatcher()

    fun setModelPath(context: Context, uri: Uri) {
        isLoading = true
        viewModelScope.launch(dispatcher) {
            val file = copyUriToInternalStorage(context, uri, "model.gguf") ?: return@launch
            println("File: ${file.absolutePath}")
            modelPath = file.absolutePath
            loadModel()
        }
    }

    private suspend fun loadModel() {
        val modelSettings = ModelSettings(
            modelPath = modelPath,
            numberOfGpuLayers = 99
        )
        val isLoaded = inference.preloadModel(modelSettings){ true }
        // Set backend thinking mode to mirror UI default
        try {
            setGlobalThinkingMode(isThinkingEnabled)
        } catch (_: Throwable) {}
        inference.setSamplingParams(SamplingSettings())
        withContext(Dispatchers.Main){
            this@ChatViewModel.isLoaded = isLoaded
            isLoading = false
        }

    }
    @OptIn(ExperimentalUuidApi::class)
    fun sendMessage() = viewModelScope.launch(Dispatchers.IO){
        if (!isLoaded) return@launch
        val prompt = sanitizeUserInput(userMessage)
        val effectivePrompt = if (isThinkingEnabled) {
            injectThinkingInstruction(prompt)
        } else prompt
        userMessage = ""
        val userMessage = ChatMessage(
            message = mutableStateOf(prompt),
            type = ChatMessage.Type.User,
            id = Uuid.random().toString()
        )
        messages += userMessage
        var answerIndex: Int
        var thinkingIndex = -1
        val answerMessage = ChatMessage(
            message = mutableStateOf(""),
            type = ChatMessage.Type.Bot,
            id = Uuid.random().toString(),
            isThinking = false
        )
        messages += answerMessage
        answerIndex = messages.size - 1
        // Stream: detect initial <think> and optionally route until </think>
        var startedWithThink: Boolean? = null
        var inThinking = false
        val pending = StringBuilder()
        val answerBuf = StringBuilder()
        val thinkingBuf = StringBuilder()
        var startNs = 0L
        val mainHandler = Handler(Looper.getMainLooper())
        var uiScheduled = false
        val FLUSH_DELAY_MS = 16L
        val opener = "<think>"
        val closer = "</think>"
        val openerLen = opener.length
        val closerLen = closer.length
        fun ensureThinkingBubble() {
            if (thinkingIndex != -1) return
            val thinkingMessage = ChatMessage(
                message = mutableStateOf(""),
                type = ChatMessage.Type.Bot,
                id = Uuid.random().toString(),
                isThinking = true
            )
            val list = messages.toMutableList()
            list.add(answerIndex, thinkingMessage)
            messages = list
            thinkingIndex = answerIndex
            answerIndex += 1
        }
        fun postToUi() {
            if (answerBuf.isEmpty() && thinkingBuf.isEmpty()) return
            if (uiScheduled) return
            uiScheduled = true
            mainHandler.postDelayed({
                val a = if (answerBuf.isNotEmpty()) answerBuf.toString() else ""
                val t = if (thinkingBuf.isNotEmpty()) thinkingBuf.toString() else ""
                answerBuf.clear()
                thinkingBuf.clear()
                if (a.isNotEmpty()) messages[answerIndex].message.value += a
                if (thinkingIndex != -1 && t.isNotEmpty()) messages[thinkingIndex].message.value += t
                uiScheduled = false
            }, FLUSH_DELAY_MS)
        }
        fun flush(force: Boolean = false) {
            // Coalesce to at most one pending main-thread update
            if (!force) {
                postToUi()
                return
            }
            // Force: push immediately on main
            mainHandler.post {
                val a = if (answerBuf.isNotEmpty()) answerBuf.toString() else ""
                val t = if (thinkingBuf.isNotEmpty()) thinkingBuf.toString() else ""
                answerBuf.clear()
                thinkingBuf.clear()
                if (a.isNotEmpty()) messages[answerIndex].message.value += a
                if (thinkingIndex != -1 && t.isNotEmpty()) messages[thinkingIndex].message.value += t
                uiScheduled = false
            }
        }
        inference.chat(
            prompt = effectivePrompt,
            maxTokens = 1024,
            onGenerate = {
                when(it){
                    is GenerationEvent.Error -> println("Error: ${it.error}")
                    GenerationEvent.Generated -> {
                        isGenerating = false
                        // final flush
                        flush(force = true)
                        // Strip placeholders and trailing stop/control artifacts, trim whitespace for the answer bubble
                        messages[answerIndex].message.value = sanitizeModelOutput(messages[answerIndex].message.value)
                    }
                    is GenerationEvent.Generating -> {
                        if (startNs == 0L) startNs = System.nanoTime()
                        pending.append(it.text)
                        parse@ while (pending.isNotEmpty()) {
                            if (startedWithThink == null) {
                                // Need at least openerLen chars to decide
                                // Skip leading whitespace but preserve it if not <think>
                                var i = 0
                                while (i < pending.length && pending[i].isWhitespace()) i++
                                if (pending.length - i < openerLen) break@parse
                                if (pending.regionMatches(i, opener, 0, openerLen)) {
                                    // Starts with <think>
                                    // Emit any whitespace before opener to thinking (for completeness)
                                    if (i > 0) {
                                        ensureThinkingBubble()
                                        if (isThinkingEnabled) thinkingBuf.append(pending.substring(0, i))
                                    }
                                    pending.delete(0, i + openerLen)
                                    startedWithThink = true
                                    inThinking = true
                                    ensureThinkingBubble()
                                    continue@parse
                                } else {
                                    // Not a <think> start → everything is answer
                                    startedWithThink = false
                                    if (i > 0) {
                                        // Move whitespace into answer
                                        answerBuf.append(pending.substring(0, i))
                                        pending.delete(0, i)
                                    }
                                }
                            }
                            if (inThinking) {
                                val idx = pending.indexOf(closer)
                                if (idx >= 0) {
                                    // Emit thought up to closer
                                    if (idx > 0 && isThinkingEnabled) thinkingBuf.append(pending.substring(0, idx))
                                    pending.delete(0, idx + closerLen)
                                    inThinking = false
                                    // Remainder goes to answer
                                    if (pending.isNotEmpty()) {
                                        answerBuf.append(pending)
                                        pending.setLength(0)
                                    }
                                    break@parse
                                } else {
                                    // Emit safe prefix leaving tail to catch split closer
                                    val safe = pending.length - (closerLen - 1)
                                    if (safe > 0) {
                                        val part = pending.substring(0, safe)
                                        if (isThinkingEnabled) thinkingBuf.append(part)
                                        pending.delete(0, safe)
                                    }
                                    break@parse
                                }
                            } else {
                                // Answer mode: append and clear
                                answerBuf.append(pending)
                                pending.setLength(0)
                                break@parse
                            }
                        }
                        // periodic flush
                        flush()
                    }
                    GenerationEvent.Loading -> {
                        isGenerating = true
                    }
                }
            }
        )
    }

    fun cancelGeneration(){
        inference.cancelGeneration()
    }

    private suspend fun copyUriToInternalStorage(
        context: Context,
        sourceUri: Uri,
        destinationFileName: String
    ): File? = withContext(Dispatchers.IO) {
        val destinationFile = File(context.filesDir, destinationFileName)
        try {
            context.contentResolver.openInputStream(sourceUri)?.use { inputStream ->
                FileOutputStream(destinationFile).use { outputStream ->
                    inputStream.copyTo(outputStream)
                }
            }
            destinationFile
        } catch (e: IOException) {
            e.printStackTrace()
            null
        }
    }

    override fun onCleared() {
        File(modelPath).delete()
        inference.release()
        super.onCleared()
    }

    private fun sanitizeUserInput(input: String): String {
        // Remove fallbacks/placeholders and trim
        val stripped = input
            .replace(Regex("<\\|im_start\\|>\\w+", RegexOption.IGNORE_CASE), "")
            .replace(Regex("<\\|im_end\\|>", RegexOption.IGNORE_CASE), "")
            .replace(Regex("<start_of_turn>\\w+", RegexOption.IGNORE_CASE), "")
        return stripped.trim()
    }

    private fun sanitizeModelOutput(output: String): String {
        var text = output
        val stops = listOf(
            "<|im_end|>",
            "<|eot_id|>",
            "<|eom_id|>",
            "<end_of_turn>",
            "<|endoftext|>",
            "<|end|>"
        )
        for (s in stops) {
            val idx = text.indexOf(s)
            if (idx >= 0) {
                text = text.substring(0, idx)
            }
        }
        // If thinking is disabled, strip any residual <think>...</think> the model might emit
        if (!isThinkingEnabled) {
            text = text.replace(Regex("<think>[\\s\\S]*?</think>", RegexOption.IGNORE_CASE), "")
        }
        // Remove leading role/sentinel artifacts that might slip in
        text = text.replace(Regex("^(\\s*)(assistant:|<\\|assistant\\|>|<start_of_turn>assistant)\\s*", RegexOption.IGNORE_CASE), "")
        return text.trim()
    }

    private fun injectThinkingInstruction(user: String): String {
        val instruction = "Wrap internal reasoning in <think> and </think>. After </think>, provide the final answer clearly without additional preamble."
        return "$instruction\n\n$user"
    }

}