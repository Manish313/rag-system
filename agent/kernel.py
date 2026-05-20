import os
import logging
from openai import AsyncOpenAI
from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.open_ai import (
    OpenAIChatCompletion,
    OpenAIChatPromptExecutionSettings,
)
from semantic_kernel.connectors.ai.function_choice_behavior import FunctionChoiceBehavior
from agent.plugins import ToolsPlugin

logger = logging.getLogger(__name__)

def create_kernel() -> Kernel:
    kernel = Kernel()

    groq_client = AsyncOpenAI(
        api_key=os.environ["GROQ_API_KEY"],  # raise immediately if missing
        base_url="https://api.groq.com/openai/v1",
    )

    kernel.add_service(
        OpenAIChatCompletion(
            service_id="chat",
            ai_model_id="llama-3.1-8b-instant",
            async_client=groq_client,
        )
    )
    kernel.add_plugin(ToolsPlugin(), plugin_name="tools")
    return kernel

def get_execution_settings() -> OpenAIChatPromptExecutionSettings:
    return OpenAIChatPromptExecutionSettings(
        service_id="chat",
        max_tokens=1024,
        temperature=0.2,
        function_choice_behavior=FunctionChoiceBehavior.Auto(),  # enables tool calling
    )