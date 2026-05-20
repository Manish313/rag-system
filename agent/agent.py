from agent.kernel import create_kernel, get_execution_settings
from semantic_kernel.functions import KernelArguments

SYSTEM_PROMPT = """
You are a production AI assistant.

Tools:
- rag_search: internal knowledge base
- web_search: internet search
- convert_currency: currency conversion

Rules:
- Prefer RAG for internal knowledge
- Use web for latest info
- Be concise and accurate
"""


async def run_agents(user_input: str) -> str:
    kernel = create_kernel()
    settings = get_execution_settings()

    try:
        prompt = f"{SYSTEM_PROMPT}\n\nUser: {user_input}"

        result = await kernel.invoke_prompt(
            prompt=prompt,
            settings=settings
        )

        return str(result)

    except Exception as e:
        return f"Agent error: {str(e)}"