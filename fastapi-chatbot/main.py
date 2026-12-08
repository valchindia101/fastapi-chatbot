import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.8:latest")
DB_PATH = BASE_DIR / "chat_history.db"

app = FastAPI(title="FastAPI Local Ollama Chatbot")


# --- Tools (Functions Ollama can call) ---
def get_current_utc_time() -> str:
    """Return the current date and time in UTC (ISO-8601 format)."""
    return datetime.now(timezone.utc).isoformat()


def calculate_percentage(part: float, whole: float) -> dict[str, float | str]:
    """Calculate what percentage `part` is of `whole`."""
    if whole == 0:
        return {"error": "whole cannot be zero"}
    return {
        "part": part,
        "whole": whole,
        "percentage": round((part / whole) * 100, 2),
    }


TOOL_FUNCTIONS = {
    "get_current_utc_time": get_current_utc_time,
    "calculate_percentage": calculate_percentage,
}

OLLAMA_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_utc_time",
            "description": "Return the current date and time in UTC (ISO-8601 format).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_percentage",
            "description": "Calculate what percentage `part` is of `whole`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part": {"type": "number", "description": "The part value"},
                    "whole": {"type": "number", "description": "The whole value"},
                },
                "required": ["part", "whole"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are a helpful, concise AI assistant running locally via Ollama. "
    "Use your available tools when exact time or math calculations help."
)


# --- SQLite Persistence ---
def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_session_id ON messages(session_id, id)"
        )
        conn.commit()


def save_message(session_id: str, role: str, content: str) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO messages (session_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (session_id, role, content, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()


def load_ollama_messages(session_id: str) -> list[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT role, content
            FROM messages
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()

    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for role, content in rows:
        mapped_role = "assistant" if role == "model" else role
        messages.append({"role": mapped_role, "content": content})
    return messages


def delete_history(session_id: str) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        conn.commit()


init_db()


class ChatRequest(BaseModel):
    session_id: str = "default"
    message: str
    model: str | None = None


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open(BASE_DIR / "index.html", "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/models")
async def list_ollama_models():
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            resp.raise_for_status()
            data = resp.json()
        models = [m.get("name") for m in data.get("models", []) if m.get("name")]
        return {"default_model": OLLAMA_MODEL, "models": models}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Ollama unreachable: {exc}")


@app.get("/chat/sessions")
async def list_chat_sessions():
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT
                m.session_id,
                COUNT(*) AS message_count,
                MAX(m.created_at) AS last_active,
                (
                    SELECT content
                    FROM messages sub
                    WHERE sub.session_id = m.session_id AND sub.role = 'user'
                    ORDER BY sub.id ASC
                    LIMIT 1
                ) AS first_prompt
            FROM messages m
            GROUP BY m.session_id
            ORDER BY last_active DESC
            """
        ).fetchall()

    return {
        "sessions": [
            {
                "session_id": session_id,
                "message_count": message_count,
                "last_active": last_active,
                "title": (
                    (first_prompt[:36] + "...")
                    if first_prompt and len(first_prompt) > 36
                    else (first_prompt or session_id[:8])
                ),
            }
            for session_id, message_count, last_active, first_prompt in rows
        ]
    }


@app.get("/chat/history/{session_id}")
async def get_chat_history(session_id: str):
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT role, content, created_at
            FROM messages
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()

    return {
        "session_id": session_id,
        "messages": [
            {"role": role, "content": content, "created_at": created_at}
            for role, content, created_at in rows
        ],
    }


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    model_name = (req.model or OLLAMA_MODEL).strip()
    conversation = load_ollama_messages(req.session_id)
    conversation.append({"role": "user", "content": req.message})
    save_message(req.session_id, "user", req.message)

    async def event_generator():
        assistant_chunks: list[str] = []
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                # First pass: allow tool calls
                tool_calls_collected: list[dict] = []
                async with client.stream(
                    "POST",
                    f"{OLLAMA_BASE_URL}/api/chat",
                    json={
                        "model": model_name,
                        "messages": conversation,
                        "tools": OLLAMA_TOOLS,
                        "stream": True,
                    },
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        chunk = json.loads(line)
                        msg = chunk.get("message", {})
                        if msg.get("tool_calls"):
                            tool_calls_collected.extend(msg["tool_calls"])
                        content_piece = msg.get("content", "")
                        if content_piece:
                            assistant_chunks.append(content_piece)
                            yield content_piece

                # If tools were requested, run them and stream follow-up answer
                if tool_calls_collected:
                    conversation.append(
                        {
                            "role": "assistant",
                            "content": "".join(assistant_chunks),
                            "tool_calls": tool_calls_collected,
                        }
                    )
                    for call in tool_calls_collected:
                        fn_info = call.get("function", {})
                        fn_name = fn_info.get("name", "")
                        raw_args = fn_info.get("arguments", {})
                        args = (
                            json.loads(raw_args)
                            if isinstance(raw_args, str)
                            else (raw_args or {})
                        )
                        func = TOOL_FUNCTIONS.get(fn_name)
                        result = (
                            func(**args)
                            if func
                            else {"error": f"Unknown tool: {fn_name}"}
                        )
                        conversation.append(
                            {
                                "role": "tool",
                                "content": json.dumps(result),
                            }
                        )

                    async with client.stream(
                        "POST",
                        f"{OLLAMA_BASE_URL}/api/chat",
                        json={
                            "model": model_name,
                            "messages": conversation,
                            "stream": True,
                        },
                    ) as resp2:
                        resp2.raise_for_status()
                        async for line in resp2.aiter_lines():
                            if not line:
                                continue
                            chunk = json.loads(line)
                            content_piece = chunk.get("message", {}).get("content", "")
                            if content_piece:
                                assistant_chunks.append(content_piece)
                                yield content_piece

        except Exception as exc:
            error_text = f"\n[Error: {str(exc)}]"
            assistant_chunks.append(error_text)
            yield error_text
        finally:
            full_reply = "".join(assistant_chunks).strip()
            if full_reply:
                save_message(req.session_id, "model", full_reply)

    return StreamingResponse(event_generator(), media_type="text/plain")


@app.post("/chat/reset")
async def reset_chat(session_id: str = "default"):
    delete_history(session_id)
    return {"status": "reset", "session_id": session_id}