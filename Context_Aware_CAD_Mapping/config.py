import os
from dotenv import load_dotenv

load_dotenv()

QWEN_API_URL = os.getenv("QWEN_API_URL")
QWEN_API_KEY = os.getenv("QWEN_API_KEY")
QWEN_MODEL = os.getenv(
    "QWEN_MODEL",
    "Inkling-2-Mini"
)

if not QWEN_API_URL or not QWEN_API_KEY:
    raise ValueError("Missing QWEN API configuration")