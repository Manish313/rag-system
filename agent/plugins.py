from semantic_kernel.functions import kernel_function
from agent.tools import rag_tool, search_web, exchange


class ToolsPlugin:
    """Production tool plugin for Semantic Kernel"""

    @kernel_function(
        name="rag_search",
        description="Search internal company documents using RAG"
    )
    async def rag_search(self, query: str) -> str:
        try:
            result = await rag_tool.ainvoke({"query": query})
            return result.get("answer", "No relevant document found.")
        except Exception as e:
            return f"RAG error: {str(e)}"

    @kernel_function(
        name="web_search",
        description="Search the web for real-time information"
    )
    async def web_search(self, query: str) -> str:
        try:
            result = await search_web.ainvoke({"query": query})
            return result.get("answer", "No web result found.")
        except Exception as e:
            return f"Web error: {str(e)}"

    @kernel_function(
        name="convert_currency",
        description="Convert currency like '1 USD to INR'"
    )
    async def convert_currency(self, input: str) -> str:
        try:
            result = await exchange.ainvoke({"input": input})
            return result.get("answer", "Conversion failed.")
        except Exception as e:
            return f"Exchange error: {str(e)}"