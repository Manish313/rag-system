from prisma import Prisma
from datetime import datetime
from typing import Optional
import json

db = Prisma()

async def connect_db():
    if not db.is_connected():
        await db.connect()

async def disconnect_db():
    if db.is_connected():
        await db.disconnect()

def clean_json(data):
    if not data:
        return None

    def sanitize(obj):
        if isinstance(obj, dict):
            return {
                k: sanitize(v)
                for k, v in obj.items()
                if v is not None  # 🔥 REMOVE None values
            }
        elif isinstance(obj, list):
            return [sanitize(v) for v in obj if v is not None]
        elif isinstance(obj, (str, int, float, bool)):
            return obj
        else:
            return str(obj)  # fallback

    cleaned = sanitize(data)

    # 🔥 If empty after cleaning → return None
    return cleaned if cleaned else None

async def load_long_term_memory(session_id: str, limit: int = 50, full: bool = False):
    await connect_db()

    records = await db.memory.find_many(
        where={"sessionId": session_id},
        order={"createdAt": "desc"},
        take=limit
    )

    # oldest → newest
    records = list(reversed(records))

    if not full:
        # minimal data for LLM-safe mode
        return [
            {
                "_id": getattr(r, "_id", None),
                "role": r.role,
                "content": r.content,
                "createdAt": r.createdAt
            }
            for r in records
        ]

    # full data mode: include tool, rag, and everything
    formatted_records = []
    for r in records:
        rag_data = getattr(r, "rag", None) or {}
        formatted_records.append({
            "_id": getattr(r, "_id", None),
            "role": r.role,
            "content": r.content,
            "sessionId": getattr(r, "sessionId", None),
            "createdAt": r.createdAt,
            "tool": getattr(r, "tool", None),
            "rag": {
                "contexts": rag_data.get("contexts", []),
                "deepeval": rag_data.get("deepeval"),
                "llm_judge": rag_data.get("llm_judge"),
                "ragas": rag_data.get("ragas")
            }
        })

    return formatted_records

async def save_long_term_memory(messages: list, session_id: str):
    await connect_db()

    for msg in messages:
        rag_clean = clean_json(msg.get("rag"))

        doc = {
            "role": msg.get("role"),
            "content": msg.get("content"),
            "sessionId": session_id,
            "tool": msg.get("tool"),
            "rag": json.dumps(rag_clean) if rag_clean else None,
        }

        await db.memory.create(data=doc)

SESSION_STORE = {}

def get_session(session_id: str):
    return SESSION_STORE.get(session_id, [])


def add_to_session(session_id: str, role: str, content: str):
    if session_id not in SESSION_STORE:
        SESSION_STORE[session_id] = []

    SESSION_STORE[session_id].append({
        "role": role,
        "content": content
    })

    # Limit session size
    SESSION_STORE[session_id] = SESSION_STORE[session_id][-10:]