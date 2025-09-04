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

import android.net.Uri
import androidx.activity.compose.ManagedActivityResultLauncher
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.StartOffset
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.systemBars
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Switch
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.Text
import androidx.compose.material3.TextField
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.runtime.Composable
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.foundation.clickable
import androidx.compose.foundation.text.BasicText
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.dilivva.inferkt.setGlobalThinkingMode
import com.dilivva.inferkt.android.R

@Composable
fun ChatScreen() {
    val context = LocalContext.current
    val viewModel = viewModel<ChatViewModel>()
    val modelPicker = rememberModelPicker {
        viewModel.setModelPath(context, it)
    }

    Column(modifier = Modifier
        .fillMaxSize()
        .windowInsetsPadding(WindowInsets.systemBars)
        .imePadding()
        .background(Color.White)
        .padding(16.dp)) {
        TopBar(viewModel)
        Box(modifier = Modifier.weight(1f)) {
            LazyColumn(
                state = rememberLazyListState(),
                modifier = Modifier.align(Alignment.BottomStart)
                    .padding(horizontal = 10.dp, vertical = 20.dp),
                contentPadding = PaddingValues(vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(5.dp)
            ) {
                items(viewModel.messages, key = { it.id }) { msg ->
                    ChatItem(msg)
                }

            }
        }
        if (viewModel.isLoaded){
            ChatControl(viewModel)
        }else{
            if (viewModel.isLoading){
                CircularProgressIndicator(
                    modifier = Modifier.align(Alignment.CenterHorizontally)
                )
            }else {
                ModelControl {
                    modelPicker.launch(arrayOf("*/*"))
                }
            }
        }

    }

}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun TopBar(viewModel: ChatViewModel) {
    TopAppBar(
        title = { Text(text = LocalContext.current.getString(R.string.app_name)) },
        actions = {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Switch(checked = viewModel.isThinkingEnabled, onCheckedChange = {
                    viewModel.isThinkingEnabled = it
                    try { setGlobalThinkingMode(it) } catch (_: Throwable) {}
                })
                Text("Thinking")
            }
        }
    )
}

@Composable
private fun ChatItem(chatMessage: ChatMessage){
    Column(modifier = Modifier.fillMaxWidth()) {
        when (chatMessage.type) {
            ChatMessage.Type.User -> {
                Text(
                    text = chatMessage.message.value,
                    color = Color.White,
                    modifier = Modifier.align(Alignment.End)
                        .background(Color.Blue, RoundedCornerShape(16.dp))
                        .padding(8.dp)
                )
            }

            ChatMessage.Type.Bot -> {
                Column(
                    modifier = Modifier.align(Alignment.Start)
                        .background(Color(0xFFF4F4F5), RoundedCornerShape(12.dp))
                        .padding(10.dp)
                ) {
                    // Collapsible thinking bubble or final answer bubble
                    if (chatMessage.isThinking) {
                        CollapsibleThinking(text = chatMessage.message.value)
                    } else if (chatMessage.message.value.isNotBlank()) {
                        val isStreaming = chatMessage.message.value.length < 100000
                        if (isStreaming) BasicText(text = chatMessage.message.value) else Text(text = chatMessage.message.value, color = Color.Black)
                    }
                }
            }
        }
    }
}

@Composable
private fun CollapsibleThinking(text: String) {
    val expanded = remember { mutableStateOf(false) }
    Column(
        modifier = Modifier
            .background(Color(0xFFEFEFF1), RoundedCornerShape(10.dp))
            .padding(8.dp)
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
            modifier = Modifier
                .fillMaxWidth()
                .clickable { expanded.value = !expanded.value }
        ) {
            Text("Thinking", color = Color.Gray)
            Text(
                text = if (expanded.value) "Hide" else "Show",
                color = Color.Gray,
                modifier = Modifier
                    .clip(RoundedCornerShape(6.dp))
                    .background(Color(0xFFDADAE0))
                    .padding(horizontal = 6.dp, vertical = 2.dp)
                    .padding(2.dp)
                    .clickable { expanded.value = !expanded.value }
            )
        }
        if (expanded.value && text.isNotBlank()) {
            BasicText(text = text)
        }
    }
}

@Composable
private fun ThinkingIndicator(label: String){
    Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        Dot()
        Dot(delayMs = 150)
        Dot(delayMs = 300)
        Text(
            text = label,
            color = Color.Gray,
            modifier = Modifier.padding(start = 2.dp)
        )
    }
}

@Composable
private fun Dot(delayMs: Int = 0){
    val transition = rememberInfiniteTransition()
    val alpha = transition.animateFloat(
        initialValue = 0.3f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 900, easing = LinearEasing),
            repeatMode = RepeatMode.Reverse,
            initialStartOffset = StartOffset(delayMs)
        )
    )
    Box(
        modifier = Modifier
            .size(6.dp)
            .clip(CircleShape)
            .background(Color.Gray.copy(alpha = alpha.value))
    )
}

@Composable
private fun ModelControl(onClick: () -> Unit){
    Button(
        modifier = Modifier.fillMaxWidth().height(40.dp),
        onClick = onClick
    ) {
        Text("Pick a model")
    }
}

@Composable
private fun ChatControl(viewModel: ChatViewModel){
    Row(
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        TextField(
            viewModel.userMessage,
            onValueChange = { viewModel.userMessage = it },
            modifier = Modifier.weight(1f)
        )
        Button(
            modifier = Modifier.padding(5.dp),
            onClick = {
                if (viewModel.isGenerating) viewModel.cancelGeneration()
                else viewModel.sendMessage()
            }
        ) {
            Text(if (viewModel.isGenerating) "Stop" else "Send")
        }
    }
}

@Composable
private fun rememberModelPicker(onPicked: (Uri) -> Unit): ManagedActivityResultLauncher<Array<String>, Uri?> {
   return rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { it?.let(onPicked) }
}