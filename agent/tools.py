import os
import sympy as sp
import httpx

from langchain_core.tools import tool
from tavily import TavilyClient
from retriever import query_rag
from guardrails import tool_input_guardrail

API_KEY = os.getenv("EXCHANGE_API_KEY")
TAVILY_KEY = os.getenv("TAVILY_KEY")

tavily = TavilyClient(api_key=TAVILY_KEY)

@tool
async def rag_tool(query: str) -> dict:
    """Use this tool ONLY when the user asks a clear, specific question 
    that requires retrieving information from documents or knowledge base.

    DO NOT use this tool for vague inputs like:
    - "rag"
    - "info"
    - "tell me something"

    ALWAYS pass a full, meaningful question as 'query'.
    """
    safety = tool_input_guardrail("rag_tool", {"query": query})

    if not safety["allowed"]:
        return {
            "answer": "Blocked unsafe request",
            "contexts": [],
            "source": "rag_blocked"
        }

    try:
        result = await query_rag(query)

        answer = (result.get("answer") or "").strip()
        contexts = result.get("retrieved_contexts", [])

        # 🔥 HANDLE EMPTY RAG RESULT PROPERLY
        if not answer:
            return {
                "answer": "I couldn't find relevant information in the documents.",
                "contexts": [],
                "source": "rag_empty"
            }

        return {
            "answer": answer,
            "contexts": contexts,
            "ragas": {},
            "deepeval": {},
            "llm_judge": {},
            "source": "rag"
        }

    except Exception as e:
        return {
            "answer": f"RAG failed: {str(e)}",
            "contexts": [],
            "source": "rag_error"
        }

@tool
def calculate(expression: str) -> dict:
    """Math calculation tool"""
    try:
        safety = tool_input_guardrail("calculate", {"expression": expression})

        if not safety["allowed"]:
            return {
                "answer": "Blocked unsafe math input",
                "source": "calculator_blocked"
            }

        result = sp.sympify(expression)
        return {
            "answer": str(result),
            "source": "calculator"
        }
    except Exception:
        return {
            "answer": "Invalid expression",
            "source": "calculator"
        }

@tool
async def exchange(input: str) -> dict:
    """Convert currency values. Input format examples: '1 USD to INR' or '100 eur to usd'"""

    import re
    import httpx
    import os

    API_KEY = os.getenv("EXCHANGE_API_KEY")

    try:
        # -------------------------
        # 🔐 BASIC VALIDATION
        # -------------------------
        if not input or not isinstance(input, str):
            return {
                "answer": "Invalid input format",
                "source": "exchange_error"
            }

        # -------------------------
        # 🔍 PARSE INPUT
        # -------------------------
        match = re.search(
            r"(\d+(?:\.\d+)?)\s*([a-zA-Z]{3})\s*to\s*([a-zA-Z]{3})",
            input.lower()
        )

        if not match:
            return {
                "answer": "Invalid format. Use: '1 USD to INR'",
                "source": "exchange_format_error"
            }

        amount = float(match.group(1))
        base = match.group(2).upper()
        target = match.group(3).upper()

        # -------------------------
        # 🔐 GUARDRAIL
        # -------------------------
        safety = tool_input_guardrail("exchange", {
            "base": base,
            "target": target,
            "amount": amount
        })

        if not safety["allowed"]:
            return {
                "answer": "Blocked unsafe request",
                "source": "exchange_blocked"
            }

        # -------------------------
        # 🔐 API KEY CHECK
        # -------------------------
        if not API_KEY:
            return {
                "answer": "Missing EXCHANGE_API_KEY",
                "source": "exchange_error"
            }

        # -------------------------
        # 🌐 API CALL
        # -------------------------
        url = f"https://v6.exchangerate-api.com/v6/{API_KEY}/pair/{base}/{target}/{amount}"

        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.get(url)

            if response.status_code != 200:
                return {
                    "answer": f"API error: {response.status_code}",
                    "source": "exchange_api_error"
                }

            data = response.json()

        # -------------------------
        # ✅ SUCCESS
        # -------------------------
        if data.get("result") == "success":
            converted = data.get("conversion_result")

            return {
                "answer": f"{amount} {base} = {converted} {target}",
                "source": "exchange_api"
            }

        # -------------------------
        # ❌ FAILURE
        # -------------------------
        return {
            "answer": data.get("error-type", "Rate not found"),
            "source": "exchange_api"
        }

    except Exception as e:
        return {
            "answer": f"Error: {str(e)}",
            "source": "exchange_exception"
        }

@tool
async def search_web(query: str) -> dict:
    """Use this tool to search the web for general world knowledge, news, or real-time info."""

    try:
        safety = tool_input_guardrail("search_web", {"query": query})

        if not safety["allowed"]:
            return {
                "answer": "Blocked unsafe request",
                "source": "web_blocked"
            }
        if not TAVILY_KEY:
            return {
                "answer": "Missing TAVILY_KEY",
                "source": "web_error"
            }

        # Tavily is sync → run safely in thread
        import asyncio

        loop = asyncio.get_event_loop()
        res = await loop.run_in_executor(
            None,
            lambda: tavily.search(query=query, max_results=3)
        )

        content = "\n\n".join(
            [r.get("content", "") for r in res.get("results", [])]
        )

        return {
            "answer": content if content else "No results found",
            "source": "web"
        }

    except Exception as e:
        return {
            "answer": f"Web search failed: {str(e)}",
            "source": "web_error"
        }