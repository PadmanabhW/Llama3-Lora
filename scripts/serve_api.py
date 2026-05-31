"""FastAPI inference server for LLaMA 3 LoRA fine-tuned model.

Features:
- Health checks `/health`
- Raw generation endpoint `/generate`
- OpenAI-compatible `/v1/chat/completions` (supporting streaming)
- Premium dark-themed glassmorphic Chat Web Playground served at `/`
- Native 2x faster inference utilizing Unsloth.

Run this script with:
    $ python scripts/serve_api.py --port 8000
    OR
    $ make serve
"""

import argparse
import json
import os
import time
from threading import Thread
from typing import Any, Dict, List, Optional
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
from transformers import TextIteratorStreamer
from unsloth import FastLanguageModel

app = FastAPI(
    title="LLaMA 3 LoRA Serving API",
    description="FastAPI server for LLaMA 3 model fine-tuned using Unsloth LoRA.",
    version="1.0.0",
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and tokenizer
model = None
tokenizer = None
model_name_loaded = ""
is_adapter_loaded = False


# Pydantic Schemas for API Requests
class GenerateRequest(BaseModel):
    prompt: str
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    max_tokens: int = Field(default=256, ge=1, le=2048)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = "llama-3-8b-lora"
    messages: List[ChatMessage]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    max_tokens: int = Field(default=256, ge=1, le=2048)
    stream: bool = False


# HTML Template for Web Playground
PLAYGROUND_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>LLaMA 3 LoRA Chat Playground</title>
    <!-- Google Fonts -->
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=Fira+Code:wght@400;500&display=swap" rel="stylesheet">
    <!-- Lucide Icons -->
    <script src="https://unpkg.com/lucide@latest"></script>
    <!-- Marked Markdown Parser -->
    <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
    <!-- Highlight.js for Code Highlighting -->
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.7.0/styles/github-dark-dimmed.min.css">
    <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.7.0/highlight.min.js"></script>
    <style>
        :root {
            --bg-color: #0b0f19;
            --card-bg: rgba(17, 24, 39, 0.7);
            --primary: #8b5cf6;
            --primary-glow: rgba(139, 92, 246, 0.15);
            --accent: #06b6d4;
            --accent-glow: rgba(6, 182, 212, 0.15);
            --text-main: #f3f4f6;
            --text-muted: #9ca3af;
            --border: rgba(255, 255, 255, 0.08);
            --sidebar-width: 320px;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            background-color: var(--bg-color);
            background-image: 
                radial-gradient(circle at 10% 20%, var(--primary-glow) 0%, transparent 40%),
                radial-gradient(circle at 90% 80%, var(--accent-glow) 0%, transparent 40%);
            color: var(--text-main);
            font-family: 'Plus Jakarta Sans', sans-serif;
            height: 100vh;
            display: flex;
            overflow: hidden;
        }

        /* Sidebar Container */
        aside {
            width: var(--sidebar-width);
            background: var(--card-bg);
            backdrop-filter: blur(12px);
            border-right: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            padding: 1.5rem;
            z-index: 10;
        }

        .brand {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 2rem;
        }

        .brand-logo {
            background: linear-gradient(135deg, var(--primary), var(--accent));
            width: 2.25rem;
            height: 2.25rem;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-weight: bold;
        }

        .brand-name {
            font-family: 'Outfit', sans-serif;
            font-weight: 700;
            font-size: 1.25rem;
            letter-spacing: -0.02em;
            background: linear-gradient(to right, #ffffff, #d8b4fe);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .section-title {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
            margin-bottom: 1rem;
            margin-top: 1rem;
            font-weight: 700;
        }

        .param-group {
            margin-bottom: 1.25rem;
        }

        .param-label {
            display: flex;
            justify-content: space-between;
            font-size: 0.875rem;
            margin-bottom: 0.5rem;
            color: #d1d5db;
        }

        .param-value {
            font-family: 'Fira Code', monospace;
            font-size: 0.825rem;
            color: var(--accent);
        }

        .param-slider {
            width: 100%;
            height: 4px;
            border-radius: 2px;
            background: rgba(255, 255, 255, 0.1);
            outline: none;
            -webkit-appearance: none;
        }

        .param-slider::-webkit-slider-thumb {
            -webkit-appearance: none;
            width: 14px;
            height: 14px;
            border-radius: 50%;
            background: var(--primary);
            cursor: pointer;
            transition: transform 0.1s ease;
        }

        .param-slider::-webkit-slider-thumb:hover {
            transform: scale(1.2);
        }

        .param-textarea {
            width: 100%;
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 0.75rem;
            color: var(--text-main);
            font-family: inherit;
            font-size: 0.875rem;
            resize: none;
            height: 100px;
            outline: none;
            transition: border-color 0.2s;
        }

        .param-textarea:focus {
            border-color: var(--primary);
        }

        .model-status-card {
            margin-top: auto;
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 1rem;
        }

        .status-indicator {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-size: 0.875rem;
            font-weight: 500;
            margin-bottom: 0.5rem;
        }

        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: #10b981;
            box-shadow: 0 0 8px #10b981;
        }

        .status-details {
            font-size: 0.75rem;
            color: var(--text-muted);
            word-break: break-all;
        }

        /* Main Chat Area */
        main {
            flex-grow: 1;
            display: flex;
            flex-direction: column;
            height: 100%;
            position: relative;
        }

        header {
            height: 4.5rem;
            border-bottom: 1px solid var(--border);
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0 2rem;
            background: rgba(11, 15, 25, 0.4);
            backdrop-filter: blur(8px);
        }

        .header-title {
            font-family: 'Outfit', sans-serif;
            font-weight: 600;
            font-size: 1.125rem;
        }

        .clear-btn {
            background: transparent;
            border: 1px solid var(--border);
            border-radius: 8px;
            color: var(--text-muted);
            padding: 0.5rem 0.75rem;
            font-size: 0.875rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
            cursor: pointer;
            transition: all 0.2s;
        }

        .clear-btn:hover {
            color: var(--text-main);
            border-color: rgba(255, 255, 255, 0.2);
            background: rgba(255, 255, 255, 0.05);
        }

        /* Chat Message Container */
        .chat-container {
            flex-grow: 1;
            overflow-y: auto;
            padding: 2rem;
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
            scroll-behavior: smooth;
        }

        .message {
            display: flex;
            gap: 1rem;
            max-width: 80%;
            animation: fadeIn 0.3s ease;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .message.user {
            align-self: flex-end;
            flex-direction: row-reverse;
        }

        .message.assistant {
            align-self: flex-start;
        }

        .message-avatar {
            width: 2.25rem;
            height: 2.25rem;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.875rem;
            flex-shrink: 0;
        }

        .user .message-avatar {
            background: var(--primary);
            color: white;
        }

        .assistant .message-avatar {
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid var(--border);
            color: var(--accent);
        }

        .message-content {
            padding: 0.875rem 1.25rem;
            border-radius: 16px;
            font-size: 0.95rem;
            line-height: 1.5;
        }

        .user .message-content {
            background: linear-gradient(135deg, var(--primary), #6d28d9);
            color: white;
            border-top-right-radius: 4px;
        }

        .assistant .message-content {
            background: var(--card-bg);
            border: 1px solid var(--border);
            color: var(--text-main);
            border-top-left-radius: 4px;
        }

        /* Code block style in markdown */
        .message-content pre {
            background: rgba(0, 0, 0, 0.3);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 0.75rem;
            margin: 0.75rem 0;
            overflow-x: auto;
            font-family: 'Fira Code', monospace;
            font-size: 0.85rem;
        }

        .message-content code {
            font-family: 'Fira Code', monospace;
            background: rgba(255, 255, 255, 0.08);
            padding: 0.125rem 0.25rem;
            border-radius: 4px;
            font-size: 0.85rem;
        }

        .message-content pre code {
            background: transparent;
            padding: 0;
            border-radius: 0;
        }

        .message-content p {
            margin-bottom: 0.5rem;
        }
        .message-content p:last-child {
            margin-bottom: 0;
        }

        .message-stats {
            font-size: 0.7rem;
            color: var(--text-muted);
            margin-top: 0.25rem;
            display: flex;
            gap: 0.75rem;
        }

        .user .message-stats {
            justify-content: flex-end;
        }

        /* Input Container */
        .input-area {
            padding: 1.5rem 2rem;
            background: linear-gradient(to top, var(--bg-color) 80%, transparent);
        }

        .input-wrapper {
            position: relative;
            background: rgba(31, 41, 55, 0.4);
            border: 1px solid var(--border);
            border-radius: 14px;
            display: flex;
            align-items: center;
            padding: 0.5rem 0.75rem;
            transition: all 0.3s;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
        }

        .input-wrapper:focus-within {
            border-color: var(--primary);
            box-shadow: 0 0 15px var(--primary-glow);
            background: rgba(31, 41, 55, 0.6);
        }

        .chat-textarea {
            flex-grow: 1;
            background: transparent;
            border: none;
            outline: none;
            color: var(--text-main);
            font-family: inherit;
            font-size: 0.95rem;
            padding: 0.5rem;
            resize: none;
            height: 2.25rem;
            max-height: 120px;
            overflow-y: auto;
        }

        .send-btn {
            background: var(--primary);
            border: none;
            border-radius: 8px;
            width: 2.25rem;
            height: 2.25rem;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            cursor: pointer;
            transition: background-color 0.2s, transform 0.1s;
        }

        .send-btn:hover {
            background: #7c3aed;
        }

        .send-btn:active {
            transform: scale(0.95);
        }

        .send-btn:disabled {
            background: rgba(255, 255, 255, 0.05);
            color: var(--text-muted);
            cursor: not-allowed;
        }

        /* Bouncing Dots Loading Animation */
        .typing-indicator {
            display: flex;
            align-items: center;
            gap: 4px;
            padding: 0.5rem 0.25rem;
        }

        .typing-dot {
            width: 6px;
            height: 6px;
            background-color: var(--text-muted);
            border-radius: 50%;
            animation: bounce 1.4s infinite ease-in-out both;
        }

        .typing-dot:nth-child(1) { animation-delay: -0.32s; }
        .typing-dot:nth-child(2) { animation-delay: -0.16s; }

        @keyframes bounce {
            0%, 80%, 100% { transform: scale(0); }
            40% { transform: scale(1.0); }
        }
    </style>
</head>
<body>
    <!-- Sidebar -->
    <aside>
        <div class="brand">
            <div class="brand-logo">
                <i data-lucide="cpu" size="18"></i>
            </div>
            <div class="brand-name">LLaMA 3 LoRA</div>
        </div>

        <div class="section-title">Generation Parameters</div>
        
        <div class="param-group">
            <div class="param-label">
                <span>Temperature</span>
                <span id="temp-val" class="param-value">0.7</span>
            </div>
            <input type="range" id="temp-slider" class="param-slider" min="0" max="1.5" step="0.1" value="0.7">
        </div>

        <div class="param-group">
            <div class="param-label">
                <span>Max New Tokens</span>
                <span id="max-tokens-val" class="param-value">256</span>
            </div>
            <input type="range" id="max-tokens-slider" class="param-slider" min="64" max="1024" step="64" value="256">
        </div>

        <div class="param-group">
            <div class="param-label">
                <span>Top P</span>
                <span id="topp-val" class="param-value">0.9</span>
            </div>
            <input type="range" id="topp-slider" class="param-slider" min="0.1" max="1.0" step="0.05" value="0.9">
        </div>

        <div class="section-title">System Prompt</div>
        <div class="param-group">
            <textarea id="system-prompt" class="param-textarea" placeholder="Enter system instructions here...">You are a helpful, respectful, and honest assistant. Answer tasks accurately and directly.</textarea>
        </div>

        <!-- Status Card -->
        <div class="model-status-card">
            <div class="status-indicator">
                <div class="status-dot"></div>
                <span>Server Running</span>
            </div>
            <div class="status-details">
                <p><strong>Model:</strong> <span id="lbl-model">Loading...</span></p>
                <p><strong>LoRA Loaded:</strong> <span id="lbl-lora">Loading...</span></p>
            </div>
        </div>
    </aside>

    <!-- Main Content -->
    <main>
        <header>
            <div class="header-title">Web Interactive Playground</div>
            <button class="clear-btn" id="btn-clear">
                <i data-lucide="trash-2" size="16"></i>
                Clear Conversation
            </button>
        </header>

        <!-- Chat History -->
        <div class="chat-container" id="chat-box">
            <!-- System Greeting -->
            <div class="message assistant">
                <div class="message-avatar">
                    <i data-lucide="bot" size="16"></i>
                </div>
                <div>
                    <div class="message-content">
                        Hello! I am LLaMA 3, augmented with custom LoRA weights. How can I assist you with your tasks today?
                    </div>
                </div>
            </div>
        </div>

        <!-- Chat Input -->
        <div class="input-area">
            <div class="input-wrapper">
                <textarea id="chat-input" class="chat-textarea" placeholder="Type a message..." rows="1"></textarea>
                <button id="btn-send" class="send-btn">
                    <i data-lucide="send" size="16"></i>
                </button>
            </div>
        </div>
    </main>

    <script>
        // Initialize Marked for markdown rendering
        marked.setOptions({
            highlight: function(code, lang) {
                if (lang && hljs.getLanguage(lang)) {
                    return hljs.highlight(code, { language: lang }).value;
                }
                return hljs.highlightAuto(code).value;
            },
            breaks: true
        });

        // Initialize Lucide Icons
        lucide.createIcons();

        // DOM elements
        const chatBox = document.getElementById('chat-box');
        const chatInput = document.getElementById('chat-input');
        const btnSend = document.getElementById('btn-send');
        const btnClear = document.getElementById('btn-clear');
        
        const tempSlider = document.getElementById('temp-slider');
        const tempVal = document.getElementById('temp-val');
        const maxTokensSlider = document.getElementById('max-tokens-slider');
        const maxTokensVal = document.getElementById('max-tokens-val');
        const toppSlider = document.getElementById('topp-slider');
        const toppVal = document.getElementById('topp-val');
        const systemPromptArea = document.getElementById('system-prompt');

        const lblModel = document.getElementById('lbl-model');
        const lblLora = document.getElementById('lbl-lora');

        // State variables
        let chatHistory = [];
        let isGenerating = false;

        // Auto-update slider value label displays
        tempSlider.addEventListener('input', (e) => tempVal.textContent = e.target.value);
        maxTokensSlider.addEventListener('input', (e) => maxTokensVal.textContent = e.target.value);
        toppSlider.addEventListener('input', (e) => toppVal.textContent = e.target.value);

        // Auto-grow textarea
        chatInput.addEventListener('input', function() {
            this.style.height = 'auto';
            this.style.height = (this.scrollHeight - 10) + 'px';
        });

        // Clear chat
        btnClear.addEventListener('click', () => {
            chatHistory = [];
            chatBox.innerHTML = `
                <div class="message assistant">
                    <div class="message-avatar"><i data-lucide="bot" size="16"></i></div>
                    <div>
                        <div class="message-content">
                            Conversation cleared. How can I help you?
                        </div>
                    </div>
                </div>
            `;
            lucide.createIcons();
        });

        // Fetch model status on load
        async function fetchStatus() {
            try {
                const response = await fetch('/health');
                const data = await response.json();
                lblModel.textContent = data.model_loaded;
                lblLora.textContent = data.is_adapter ? "Active (Local)" : "Inactive (Base Model)";
            } catch (err) {
                console.error("Failed to fetch server health status", err);
                lblModel.textContent = "Offline";
                lblLora.textContent = "Offline";
            }
        }
        fetchStatus();

        // Send message
        btnSend.addEventListener('click', sendMessage);
        chatInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        });

        async function sendMessage() {
            const query = chatInput.value.trim();
            if (!query || isGenerating) return;

            isGenerating = true;
            btnSend.disabled = true;
            chatInput.value = '';
            chatInput.style.height = '2.25rem'; // reset

            // Append User Message to UI
            appendMessage('user', query);
            
            // Prepare OpenAI messages array
            const apiMessages = [];
            const systemPrompt = systemPromptArea.value.trim();
            if (systemPrompt) {
                apiMessages.push({ role: 'system', content: systemPrompt });
            }
            
            // Add conversation history
            chatHistory.forEach(msg => {
                apiMessages.push({ role: msg.role, content: msg.content });
            });
            apiMessages.push({ role: 'user', content: query });

            // Append assistant loading placeholder
            const msgDiv = document.createElement('div');
            msgDiv.className = 'message assistant';
            
            const avatarDiv = document.createElement('div');
            avatarDiv.className = 'message-avatar';
            avatarDiv.innerHTML = '<i data-lucide="bot" size="16"></i>';
            
            const contentContainer = document.createElement('div');
            const bubbleDiv = document.createElement('div');
            bubbleDiv.className = 'message-content';
            
            const typingIndicator = document.createElement('div');
            typingIndicator.className = 'typing-indicator';
            typingIndicator.innerHTML = `
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
            `;
            bubbleDiv.appendChild(typingIndicator);
            contentContainer.appendChild(bubbleDiv);
            msgDiv.appendChild(avatarDiv);
            msgDiv.appendChild(contentContainer);
            chatBox.appendChild(msgDiv);
            chatBox.scrollTop = chatBox.scrollHeight;
            lucide.createIcons();

            // Request details
            const requestPayload = {
                messages: apiMessages,
                temperature: parseFloat(tempSlider.value),
                max_tokens: parseInt(maxTokensSlider.value),
                top_p: parseFloat(toppSlider.value),
                stream: true
            };

            let fullText = "";
            const startTime = performance.now();
            
            try {
                const response = await fetch('/v1/chat/completions', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(requestPayload)
                });

                if (!response.ok) {
                    throw new Error(`HTTP Error ${response.status}`);
                }

                const reader = response.body.getReader();
                const decoder = new TextDecoder();
                bubbleDiv.innerHTML = ""; // clear loader dots

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;

                    const chunk = decoder.decode(value);
                    const lines = chunk.split('\\n');
                    
                    for (let line of lines) {
                        line = line.trim();
                        if (!line || line === 'data: [DONE]') continue;
                        
                        if (line.startsWith('data: ')) {
                            try {
                                const parsed = JSON.parse(line.slice(6));
                                const content = parsed.choices[0]?.delta?.content || "";
                                fullText += content;
                                bubbleDiv.innerHTML = marked.parse(fullText);
                                chatBox.scrollTop = chatBox.scrollHeight;
                            } catch (e) {
                                // Ignore json parsing errors on partial chunks
                            }
                        }
                    }
                }

                const endTime = performance.now();
                const latencySec = ((endTime - startTime) / 1000).toFixed(2);
                
                // Estimate token count roughly by word count * 1.3
                const wordCount = fullText.split(/\\s+/).length;
                const tokenEstimate = Math.round(wordCount * 1.3);
                const tokensPerSec = (tokenEstimate / latencySec).toFixed(1);

                // Add stats element
                const statsDiv = document.createElement('div');
                statsDiv.className = 'message-stats';
                statsDiv.innerHTML = `
                    <span>⏱️ Latency: ${latencySec}s</span>
                    <span>⚡ Speed: ${tokensPerSec} tokens/s</span>
                    <span>📏 Est. Tokens: ${tokenEstimate}</span>
                `;
                contentContainer.appendChild(statsDiv);
                
                // Add to history
                chatHistory.push({ role: 'user', content: query });
                chatHistory.push({ role: 'assistant', content: fullText });

            } catch (err) {
                console.error("Inference failed", err);
                bubbleDiv.innerHTML = `<span style="color: #ef4444;">⚠️ Error: Generation failed. Make sure the server is responsive.</span>`;
            } finally {
                isGenerating = false;
                btnSend.disabled = false;
                chatBox.scrollTop = chatBox.scrollHeight;
                // Highlight code blocks
                document.querySelectorAll('pre code').forEach((el) => {
                    hljs.highlightElement(el);
                });
            }
        }

        function appendMessage(role, text) {
            const msgDiv = document.createElement('div');
            msgDiv.className = `message ${role}`;
            
            const avatarDiv = document.createElement('div');
            avatarDiv.className = 'message-avatar';
            avatarDiv.innerHTML = role === 'user' ? '<i data-lucide="user" size="16"></i>' : '<i data-lucide="bot" size="16"></i>';
            
            const textDiv = document.createElement('div');
            textDiv.className = 'message-content';
            textDiv.innerHTML = marked.parse(text);
            
            msgDiv.appendChild(avatarDiv);
            msgDiv.appendChild(textDiv);
            chatBox.appendChild(msgDiv);
            chatBox.scrollTop = chatBox.scrollHeight;
            lucide.createIcons();

            // Highlight code blocks
            document.querySelectorAll('pre code').forEach((el) => {
                hljs.highlightElement(el);
            });
        }
    </script>
</body>
</html>
"""


# CLI Argument Parser
def parse_args():
    parser = argparse.ArgumentParser(
        description="FastAPI deployment server for LLaMA 3 LoRA adapter."
    )
    parser.add_argument(
        "--host", type=str, default="0.0.0.0", help="Binding host."
    )
    parser.add_argument("--port", type=int, default=8000, help="Port to run on.")
    parser.add_argument(
        "--adapter_path",
        type=str,
        default="./adapter",
        help="Path to local adapter directory.",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="unsloth/llama-3-8b-bnb-4bit",
        help="Base model to load if adapter is not found.",
    )
    return parser.parse_args()


# Startup Event: Load Model
@app.on_event("startup")
def startup_load_model():
    global model, tokenizer, model_name_loaded, is_adapter_loaded
    args = parse_args()

    # Determine adapter presence
    model_to_load = args.base_model
    if os.path.exists(args.adapter_path) and os.path.isdir(args.adapter_path):
        if os.path.exists(os.path.join(args.adapter_path, "adapter_config.json")):
            model_to_load = args.adapter_path
            is_adapter_loaded = True

    print(f"🤖 Loading model: {model_to_load}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_to_load,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
    )
    
    # Enable 2x faster native inference
    FastLanguageModel.for_inference(model)

    model_name_loaded = model_to_load
    print(f"✅ Model loaded successfully! Fast inference active.")


# Helper function to convert ChatMessage lists to Alpaca style prompt
def format_chat_messages(messages: List[ChatMessage]) -> str:
    formatted = ""
    system_prompt = ""
    
    for msg in messages:
        if msg.role == "system":
            system_prompt = msg.content
        elif msg.role == "user":
            formatted += f"### Instruction:\n{msg.content}\n\n"
        elif msg.role == "assistant":
            formatted += f"### Response:\n{msg.content}\n\n"

    # Prepend system prompt to the overall compilation if defined
    if system_prompt:
        formatted = f"System Guideline:\n{system_prompt}\n\n" + formatted

    # Append response tag for the next generated sequence
    formatted += "### Response:\n"
    return formatted


# GET / - Web UI Chat Playground
@app.on_event("startup")
def setup_playground_routes():
    # Make sure we declare root path handler
    pass


@app.get("/", response_class=HTMLResponse)
def get_playground():
    return HTMLResponse(content=PLAYGROUND_HTML)


# GET /health - Check server health
@app.get("/health")
@app.get("/status")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model_name_loaded,
        "is_adapter": is_adapter_loaded,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "timestamp": time.time(),
    }


# POST /generate - Simple prompt generation
@app.post("/generate")
def generate_text(req: GenerateRequest):
    if not model or not tokenizer:
        raise HTTPException(
            status_code=503, detail="Model is not loaded on server."
        )

    inputs = tokenizer(req.prompt, return_tensors="pt").to(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    
    start_time = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            do_sample=req.temperature > 0.0,
            repetition_penalty=1.2,
            eos_token_id=tokenizer.eos_token_id,
        )
    latency = time.time() - start_time
    
    generated_ids = outputs[0][inputs.input_ids.shape[1] :]
    text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    return {
        "generated_text": text,
        "metrics": {
            "latency_sec": round(latency, 2),
            "num_tokens": len(generated_ids),
            "tokens_per_sec": round(len(generated_ids) / latency, 2)
            if latency > 0
            else 0,
        },
    }


# POST /v1/chat/completions - OpenAI compatible chat completions
@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    if not model or not tokenizer:
        raise HTTPException(
            status_code=503, detail="Model is not loaded on server."
        )

    prompt = format_chat_messages(req.messages)
    inputs = tokenizer(prompt, return_tensors="pt").to(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if req.stream:
        # Define streaming generator
        def stream_generator():
            streamer = TextIteratorStreamer(
                tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            generation_kwargs = dict(
                **inputs,
                streamer=streamer,
                max_new_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                do_sample=req.temperature > 0.0,
                repetition_penalty=1.2,
                eos_token_id=tokenizer.eos_token_id,
            )
            # Run model generation in a background thread
            thread = Thread(target=model.generate, kwargs=generation_kwargs)
            thread.start()

            for text_chunk in streamer:
                # Strip raw markdown symbols if they get repeated weirdly
                # Format to SSE chunk
                chunk_data = {
                    "choices": [
                        {
                            "delta": {"content": text_chunk},
                            "finish_reason": None,
                            "index": 0,
                        }
                    ]
                }
                yield f"data: {json.dumps(chunk_data)}\n\n"

            # End stream token
            final_data = {
                "choices": [{"delta": {}, "finish_reason": "stop", "index": 0}]
            }
            yield f"data: {json.dumps(final_data)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            stream_generator(), media_type="text/event-stream"
        )
    
    else:
        # Non-streaming implementation
        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                do_sample=req.temperature > 0.0,
                repetition_penalty=1.2,
                eos_token_id=tokenizer.eos_token_id,
            )
        latency = time.time() - start_time
        
        generated_ids = outputs[0][inputs.input_ids.shape[1] :]
        text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        # Format to OpenAI response format
        return {
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": inputs.input_ids.shape[1],
                "completion_tokens": len(generated_ids),
                "total_tokens": inputs.input_ids.shape[1] + len(generated_ids),
            },
            "metrics": {
                "latency_sec": round(latency, 2),
                "tokens_per_sec": round(len(generated_ids) / latency, 2)
                if latency > 0
                else 0,
            },
        }


if __name__ == "__main__":
    args = parse_args()
    print(f"🚀 Booting serving app on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
