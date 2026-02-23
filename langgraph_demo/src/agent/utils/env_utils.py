import os
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv(), override=False)
OpenAI_API_KEY = os.getenv("OPENAI_API_KEY")
DeepSeek_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DeepSeek_Base_URL = os.getenv("DEEPSEEK_BASE_URL")
QWen_API_KEY = os.getenv("QWEN_API_KEY")
QWen_Base_URL = os.getenv("QWEN_BASE_URL")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
Metaso_API_KEY = os.getenv("METASO_API_KEY")
Search_base_url = os.getenv("SEARCH_BASE_URL")

Local_Base_URL = os.getenv("LOCAL_BASE_URL")
