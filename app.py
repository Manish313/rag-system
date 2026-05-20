from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from pydantic import BaseModel
import shutil
import os
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
import asyncio

from retriever import query_rag
#from ingest import ingest_documents

from agent.graph import run_agent, graph
from agent.memory import connect_db, disconnect_db, get_session, add_to_session, load_long_term_memory
from agent.memory import db

from agent.graph import handle_web_decision

from agent.agent import run_agents

from ingest import ingest_all
import threading

app = FastAPI()

class WebDecisionRequest(BaseModel):
    session_id: str
    question: str
    use_web: bool

class EvalRequest(BaseModel):
    question: str
    session_id: str = "default"

@app.on_event("startup")
async def startup():
    await connect_db()

@app.on_event("shutdown")
async def shutdown():
    await disconnect_db()

templates = Jinja2Templates(directory="templates")

UPLOAD_DIR = "data"
os.makedirs(UPLOAD_DIR, exist_ok=True)

class QueryRequest(BaseModel):
    question: str
    session_id: str = "default"

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        name="index.html",
        request=request,
        context={}
    )

class Query(BaseModel):
    question: str


@app.post("/ask")
async def ask(query: Query):
    answer = await run_agents(query.question)

    return {
        "answer": answer,
        "status": "success"
    }

@app.post("/ingest")
def ingest():
    threading.Thread(target=ingest_all).start()
    return {"message": "Ingestion started"}

@app.post("/query")
async def query(payload: QueryRequest):
    try:
        result = await run_agent(
            user_input=payload.question,
            session_id=payload.session_id
        )
        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/status")
def status():
    from ingest import get_status
    return get_status()

@app.post("/query-stream")
async def query_stream(request: QueryRequest):

    async def generator():
        async for step in graph.astream({
            "question": request.question,
            "session_id": request.session_id,
            "answer": "",
            "route": "",
            "rag_data": None
        }):
            # Stream final answer only
            if "answer" in step and step["answer"]:
                yield step["answer"]

    return StreamingResponse(generator(), media_type="text/plain")

@app.delete("/reset-db")
async def reset_db():
    try:
        await connect_db()

        deleted_count = await db.memory.delete_many()

        return {
            "status": "success",
            "deleted_count": deleted_count
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history/{session_id}")
async def get_history(session_id: str):
    records = await load_long_term_memory(session_id, full=True)
    return records

@app.get("/sessions")
async def get_sessions(limit: int = 10, offset: int = 0):
    await connect_db()

    records = await db.memory.find_many(
        order={"createdAt": "asc"}
    )

    sessions = {}

    for r in records:
        if r.sessionId not in sessions:
            sessions[r.sessionId] = {
                "session_id": r.sessionId,
                "first_message": r.content,   # 👈 renamed
                "createdAt": r.createdAt
            }

    session_list = list(sessions.values())
    session_list.sort(key=lambda x: x["createdAt"], reverse=True)
    session_list = session_list[offset: offset + limit]

    return session_list

@app.post("/query-evals")
async def query_evals(payload: EvalRequest):
    """
    Returns only the evaluation scores for a question.
    """
    try:
        # We only need the evaluations; we'll ignore the streamed answer here
        result, _ = await stream_answer_async_eval(payload.question, lambda t: None)
        if isinstance(result, dict) and "evaluations" in result:
            return result["evaluations"]
        else:
            return {"ragas": None, "deepeval": None, "llm_judge": None}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/web-decision")
async def web_decision(req: WebDecisionRequest):
    return await handle_web_decision(
        session_id=req.session_id,
        question=req.question,
        use_web=req.use_web
    )

@app.get("/mcp-health")
def mcp_health():
    return {"status": "mcp server ready"}