# NEXUS.AI — FastAPI + Local Ollama Chatbot

A lightweight, self-hosted AI chat console built with **FastAPI**, **Ollama**, and **SQLite**, featuring real-time token streaming, Python tool calling, persistent multi-session chat history, and a cyber-themed single-file web UI.

---

## Features

- **Local LLM Inference via Ollama:** Streams responses directly from local models (`llama3.2`, `qwen3`, etc.) using Ollama's `/api/chat` API—no cloud API keys required.
- **Dynamic Model Switcher:** Automatically discovers locally installed Ollama models (`/api/models`) so you can switch models from the header dropdown.
- **Tool / Function Calling:** Exposes typed Python functions (`get_current_utc_time`, `calculate_percentage`) that the model can invoke mid-conversation.
- **Persistent SQLite History:** Stores all conversation threads in `chat_history.db`, restoring message history automatically on page reload or server restart.
- **Multi-Session Sidebar:** Browse, switch between, clear, or start new conversation threads from the UI.
- **Zero-Build Cyber UI:** Single-file `index.html` with vanilla JavaScript `ReadableStream` chunk rendering and a custom SVG cyber emblem.

---

## Project Structure

```text
fastapi-chatbot/
├── main.py             # FastAPI backend, Ollama streaming client, tool handlers & SQLite persistence
├── index.html          # Cyber-themed web interface with session sidebar & model selector
├── .env                # Environment configuration (ignored by Git)
├── chat_history.db     # Auto-generated SQLite database for chat sessions
├── pyproject.toml      # Project dependencies (managed via uv)
└── README.md
