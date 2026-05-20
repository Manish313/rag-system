import uuid
from mcp.server.fastmcp import FastMCP

from agent.graph import run_agent, SYSTEM_PROMPT
from langchain_core.messages import SystemMessage
from agent.tools import rag_tool, search_web, calculate, exchange

from prompts import (
    LLM_EVAL_PROMPT,
    ANSWER_PROMPT,
    HYDE_PROMPT,
    MULTI_QUERY_PROMPT
)

from agent.memory import connect_db

# -------------------------
# INIT MCP
# -------------------------
mcp = FastMCP("rag-agent-mcp")


# -------------------------
# DB INIT (SAFE LAZY START)
# -------------------------
_db_initialized = False


async def ensure_db():
    global _db_initialized
    if not _db_initialized:
        await connect_db()
        _db_initialized = True


# -------------------------
# MAIN AGENT
# -------------------------
@mcp.tool()
async def ask_agent(
    query: str,
    session_id: str | None = None,
    debug: bool = False
) -> dict:
    try:
        await ensure_db()  # 🔥 IMPORTANT FIX

        if not session_id:
            session_id = str(uuid.uuid4())

        result = await run_agent(query, session_id)

        if debug:
            return {
                "query": query,
                "session_id": session_id,
                "result": result
            }

        return result

    except Exception as e:
        return {
            "answer": f"Agent failed: {str(e)}",
            "source": "error"
        }


# -------------------------
# DIRECT TOOLS
# -------------------------
@mcp.tool()
async def rag(query: str) -> dict:
    return await rag_tool.ainvoke({"query": query})


@mcp.tool()
async def web_search(query: str) -> dict:
    return await search_web.ainvoke({"query": query})


@mcp.tool()
def math(expression: str) -> dict:
    return calculate.invoke({"expression": expression})


@mcp.tool()
async def currency(base: str, target: str, amount: float) -> dict:
    return await exchange.ainvoke({
        "base": base,
        "target": target,
        "amount": amount
    })


@mcp.tool()
def health() -> dict:
    return {"status": "ok"}


# -------------------------
# PROMPTS
# -------------------------
@mcp.prompt()
def system_prompt():
    return [SystemMessage(content=SYSTEM_PROMPT)]


@mcp.prompt()
def hyde_prompt():
    return [SystemMessage(content=HYDE_PROMPT)]


@mcp.prompt()
def multi_query_prompt():
    return [SystemMessage(content=MULTI_QUERY_PROMPT)]


@mcp.prompt()
def llm_eval_prompt():
    return [SystemMessage(content=LLM_EVAL_PROMPT)]


# -------------------------
# START SERVER
# -------------------------
if __name__ == "__main__":
    import uvicorn

    app = mcp.streamable_http_app()

    # 🔥 debug routes
    for route in app.routes:
        print("ROUTE:", route.path)

    uvicorn.run(app, host="0.0.0.0", port=9000)