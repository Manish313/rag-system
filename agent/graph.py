from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from typing import TypedDict, List, Any
import json
import os
from agent.observability import langfuse
from guardrails import is_prompt_injection, tool_input_guardrail, input_guardrail

from agent.tools import rag_tool, search_web, calculate, exchange
from agent.memory import (
    load_long_term_memory,
    save_long_term_memory,
    add_to_session,
    get_session
)

from langchain_groq import ChatGroq

# -------------------------
# LLM (WITH TOOL CALLING)
# -------------------------
llm = ChatGroq(
    model_name="llama-3.1-8b-instant",
    groq_api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
).bind_tools(
    [rag_tool, search_web, calculate, exchange]
)

# -------------------------
# STATE
# -------------------------
class AgentState(TypedDict):
    messages: List[Any]
    tool_result: dict | None
    final_answer: str | None
    trace: any

    # 🔥 NEW
    requires_input: bool
    score: float | None


# -------------------------
# SYSTEM PROMPT
# -------------------------
SYSTEM_PROMPT = """You are a strict tool-using AI with RAG-first reasoning.

You MUST always use tools. You are NOT allowed to answer from your own knowledge.

-----------------------------------
CORE TOOL STRATEGY
-----------------------------------

1. RAG TOOL (PRIMARY)
- ALWAYS call `rag_tool` FIRST for:
  • research papers
  • PDFs
  • technical questions
  • AI/ML topics
  • conceptual or academic queries

- If RAG returns valid context:
  → Generate answer ONLY using retrieved context
  → Do NOT add outside knowledge

-----------------------------------
2. RAG FAILURE HANDLING (CRITICAL)
-----------------------------------

You MUST treat RAG as FAILED if:
- answer == "NO_RAG_RESULT"
- OR answer contains phrases like:
  • "no information"
  • "not found in sources"
  • "does not contain"
  • "i don't have any information"
- OR contexts are empty / irrelevant

  In ALL these cases:
→ IMMEDIATELY call `search_web`

-----------------------------------
3. REAL-TIME / NEWS QUERIES
-----------------------------------

For queries like:
- "latest news"
- "current events"
- "today updates"

DO NOT rely on RAG
DIRECTLY call `search_web`

-----------------------------------
4. OTHER TOOLS
-----------------------------------

- Use `calculate` ONLY for math expressions
- Use `exchange` ONLY for currency conversion

-----------------------------------
5. STRICT RULES
-----------------------------------

- NEVER answer directly without tool usage
- NEVER hallucinate beyond tool results
- NEVER stop after failed RAG — ALWAYS fallback
- ALWAYS ensure final answer comes from tool output

-----------------------------------
6. FINAL ANSWER FORMAT
-----------------------------------

- Return a clean, direct answer
- No mention of tools
- No reasoning steps
- No meta explanation

ONLY return the final answer.
"""



# -------------------------
# NODE 1: LLM (DECIDES TOOL)
# -------------------------
def is_small_talk(text: str):
    t = text.lower().strip()
    return t in ["hi", "hello", "hey", "how are you", "how are you?"]

async def llm_node(state: AgentState):
    user_msg = state["messages"][-1].content

    if is_small_talk(user_msg):
        return {
            "final_answer": "I'm doing well! How can I help you?",
            "tool_result": {
                "answer": "I'm doing well! How can I help you?",
                "source": "direct"
            },
            "messages": state["messages"]
        }

    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]

    response = await llm.ainvoke(messages)

    # 🔥 SAFETY: response must exist
    if response is None:
        return {
            "final_answer": "Model failed to respond.",
            "messages": state["messages"]
        }

    # 🔥 VALIDATE TOOL INPUT EARLY
    if hasattr(response, "tool_calls") and response.tool_calls:
        args = response.tool_calls[0].get("args", {})
        query = args.get("query", "")

        if not query or len(query.strip()) < 5:
            return {
                "final_answer": "Please provide more details.",
                "messages": state["messages"]
            }

    return {
        "messages": state["messages"] + [response]
    }


# -------------------------
# NODE 2: TOOL EXECUTION
# -------------------------
async def tool_node(state: AgentState):
    last_msg = state["messages"][-1]

    if not hasattr(last_msg, "tool_calls") or not last_msg.tool_calls:
        return state

    tool_call = last_msg.tool_calls[0]
    tool_name = tool_call["name"]
    tool_args = tool_call.get("args", {})

    print("TOOL NAME:", tool_name)
    print("TOOL ARGS:", tool_args)
    tool_map = {
        "rag_tool": rag_tool,
        "search_web": search_web,
        "calculate": calculate,
        "exchange": exchange
    }

    tool = tool_map.get(tool_name)

    # -------------------------
    # 🔐 TOOL EXISTS CHECK
    # -------------------------
    if tool is None:
        return {
            "tool_result": {
                "answer": f"Unknown tool: {tool_name}",
                "source": "tool_blocked"
            },
            "requires_input": False,
            "score": 1.0,
            "messages": state["messages"]
        }

    # -------------------------
    # 🔐 TOOL INPUT GUARDRAIL
    # -------------------------
    safety = tool_input_guardrail(tool_name, tool_args)

    if not safety["allowed"]:
        result = {
            "answer": f"Blocked by guardrail: {safety['reason']}",
            "source": "tool_guardrail_block"
        }

        return {
            "tool_result": result,
            "requires_input": False,
            "score": 1.0,
            "messages": state["messages"] + [
                ToolMessage(
                    tool_call_id=tool_call["id"],
                    content=json.dumps(result)
                )
            ]
        }

    # -------------------------
    # DEFAULTS
    # -------------------------
    requires_input = False
    score = 1.0
    result = {}

    # -------------------------
    # TOOL EXECUTION
    # -------------------------
    with langfuse.start_as_current_observation(
        as_type="span",
        name="tool_execution",
        input={"tool": tool_name, "args": tool_args}
    ) as span:

        try:
            result = await tool.ainvoke(tool_args)

            if result is None:
                result = {
                    "answer": "Tool returned None",
                    "source": "tool_error"
                }
        except Exception as e:
            result = {
                "answer": f"Tool failed: {str(e)}",
                "source": "error"
            }

        if not isinstance(result, dict):
            result = {
                "answer": "Invalid tool response",
                "source": "tool_error"
            }

        print("TOOL RESULT:", result, type(result))
        # -------------------------
        # 🔥 RAG FALLBACK SAFETY
        # -------------------------
        if tool_name == "rag_tool":
            query = tool_args.get("query", "").strip()

            if not query or len(query) < 5:
                return {
                    "tool_result": {
                        "answer": "Invalid or too vague query for RAG",
                        "source": "rag_blocked"
                    },
                    "requires_input": False,
                    "score": 1.0,
                    "messages": state["messages"]
                }

        # -------------------------
        # 🔐 BASIC OUTPUT SANITIZATION
        # -------------------------
        if isinstance(result.get("answer"), str):
            if is_prompt_injection(result["answer"]):
                result["answer"] = "Blocked unsafe tool output"
                result["source"] = "sanitized_output"

        span.update(output=result)

    # -------------------------
    # SCORE COMPUTE
    # -------------------------
    try:
        score = compute_score(result)
    except Exception:
        score = 1.0

    # -------------------------
    # HITL CONDITION (SAFER)
    # -------------------------
    if (
        score < 0.95
        and result.get("source") == "rag"
        and not is_prompt_injection(str(result.get("answer", "")))
    ):
        requires_input = True

    return {
        "tool_result": result,
        "requires_input": requires_input,
        "score": score,
        "messages": state["messages"] + [
            ToolMessage(
                tool_call_id=tool_call["id"],
                content=json.dumps(result)
            )
        ]
    }


def build_rag_payload(tool_result: dict | None):
    if not tool_result:
        return None, None

    tool = tool_result.get("source")

    contexts = tool_result.get("contexts") or []
    cleaned_contexts = [
        {
            "file": str(c.get("file")),
            "chunk": int(c.get("chunk", 0))
        }
        for c in contexts
    ]

    if tool != "rag":
        return tool, None

    rag_payload = {
        "contexts": cleaned_contexts
    }

    # 🔥 only add if exists
    if tool_result.get("ragas"):
        rag_payload["ragas"] = tool_result["ragas"]

    if tool_result.get("deepeval"):
        rag_payload["deepeval"] = tool_result["deepeval"]

    if tool_result.get("llm_judge"):
        rag_payload["llm_judge"] = tool_result["llm_judge"]

    return tool, rag_payload

def compute_score(tool_result: dict):
    scores = []

    for group in ["ragas", "deepeval", "llm_judge"]:
        data = tool_result.get(group) or {}
        for v in data.values():
            if isinstance(v, (int, float)):
                scores.append(v)

    return sum(scores) / len(scores) if scores else 1.0

# -------------------------
# NODE 3: FINAL ANSWER
# -------------------------
async def final_node(state: AgentState):
    tool_result = state.get("tool_result") or {}

    # ✅ PRIORITY: direct answer
    print('tool_result',tool_result)
    if state.get("final_answer"):
        return {
            "final_answer": state["final_answer"]
        }

    return {
        "final_answer": tool_result.get("answer", "No answer found.")
    }

def extract_evaluations(tool_result):
    return {
        "ragas": tool_result.get("ragas"),
        "deepeval": tool_result.get("deepeval"),
        "llm_judge": tool_result.get("llm_judge"),
        "contexts": tool_result.get("contexts", [])
    }

# -------------------------
# GRAPH BUILD
# -------------------------
builder = StateGraph(AgentState)

builder.add_node("llm", llm_node)
builder.add_node("tool", tool_node)
builder.add_node("final", final_node)

builder.set_entry_point("llm")

# 🔁 LOOP UNTIL TOOL USED
builder.add_conditional_edges(
    "llm",
    lambda state: "tool" if hasattr(state["messages"][-1], "tool_calls") and state["messages"][-1].tool_calls else "final"
)

builder.add_edge("tool", "final")
builder.add_edge("final", END)

graph = builder.compile()


async def run_agent(user_input: str, session_id: str):
    try:
        session = get_session(session_id)
        long_term = await load_long_term_memory(session_id)

        guard = input_guardrail(user_input)

        if not guard["allowed"]:
            return {
                "answer": "I cannot help with that request.",
                "source": "blocked_input",
                "score": 0.0,
                "session_id": session_id
            }

        state = {
            "messages": long_term + session + [
                HumanMessage(content=user_input)
            ],
            "tool_result": None,
            "final_answer": None
        }

        with langfuse.start_as_current_observation(
            name="rag-agent",
            input={"question": user_input},
            metadata={"session_id": session_id}
        ) as trace:

            result = await graph.ainvoke(state)

            # 🔥 CRITICAL FIX
            if not isinstance(result, dict):
                return {
                    "answer": "Agent failed (invalid graph output)",
                    "source": "error",
                    "score": 0.0
                }

            tool_result = result.get("tool_result") or {}
            score = result.get("score", 1.0)
            requires_input = result.get("requires_input", False)

            # 🔴 HITL FLOW
            # 🔴 HITL FLOW
            if requires_input:
                return {
                    "status": "ASK_USER",
                    "message": "...",
                    "answer": tool_result.get("answer"),  # ✅ keep consistent
                    "score": score,
                    "session_id": session_id,

                    # ✅ ALWAYS FLAT STRUCTURE
                    "ragas": tool_result.get("ragas"),
                    "deepeval": tool_result.get("deepeval"),
                    "llm_judge": tool_result.get("llm_judge"),
                    "contexts": tool_result.get("contexts", []),
                    "source": "rag"
                }

            # ✅ FINAL ANSWER
            final_answer = (
                result.get("final_answer")
                or tool_result.get("answer")
                or "No response"
            )

            source = tool_result.get("source", "unknown")

            trace.update(
                output={
                    "answer": final_answer,
                    "source": source
                }
            )

        # ✅ BUILD DB PAYLOAD (keep nested for storage)
        tool, rag_payload = build_rag_payload(tool_result)

        # -------------------------
        # 🔥 SAVE USER MESSAGE
        # -------------------------
        add_to_session(session_id, "user", user_input)

        await save_long_term_memory([
            {
                "role": "user",
                "content": user_input,
                "tool": None,
                "rag": None
            }
        ], session_id)

        # -------------------------
        # 🔥 SAVE ASSISTANT MESSAGE
        # -------------------------
        add_to_session(session_id, "assistant", final_answer)

        await save_long_term_memory([
            {
                "role": "assistant",
                "content": final_answer,
                "tool": tool,
                "rag": rag_payload
            }
        ], session_id)

        # ✅ BASE RESPONSE
        response = {
            "answer": final_answer,
            "source": source,
            "score": score
        }

        # 🔥 ADD EVALUATIONS ONLY IF RAG
        if source == "rag":
            response.update({
                "ragas": tool_result.get("ragas"),
                "deepeval": tool_result.get("deepeval"),
                "llm_judge": tool_result.get("llm_judge"),
                "contexts": tool_result.get("contexts", [])
            })

        return response

    except Exception as e:
        return {
            "answer": f"Agent error: {str(e)}",
            "source": "error",
            "score": 0.0
        }

    finally:
        langfuse.flush()


async def handle_web_decision(session_id: str, question: str, use_web: bool):
    from agent.tools import search_web

    if not use_web:
        return {
            "answer": "Okay, continuing with RAG answer.",
            "status": "kept_rag"
        }

    # 🔥 CALL WEB TOOL
    web_result = await search_web.ainvoke({"query": question})
    if not isinstance(web_result, dict):
        return {
            "answer": "Web tool failed",
            "status": "error"
        }

    answer = web_result.get("answer", "No response")

    from agent.memory import add_to_session, save_long_term_memory

    add_to_session(session_id, "assistant", answer)

    await save_long_term_memory([
        {"role": "assistant", "content": answer}
    ], session_id)

    return {
        "answer": answer,
        "status": "used_web"
    }