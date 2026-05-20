import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

TAVILY_KEY = os.getenv("TAVILY_KEY")
DATABASE_URL = os.getenv("DATABASE_URL")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")