
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("QWEN_API_URL")
API_KEY = os.getenv("QWEN_API_KEY")
MODEL = os.getenv("QWEN_MODEL")

payload = {
    "model": MODEL,
    "messages": [
        {
            "role": "user",
            "content": "Reply with: API test successful"
        }
    ],
    "temperature": 0.1,
    "max_tokens": 100
}

try:
    response = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        },
        json=payload,
        timeout=(15, 180)
    )

    print("Status:", response.status_code)
    print("Response:", response.text[:2000])

except requests.exceptions.Timeout:
    print("The model response timed out.")

except requests.exceptions.RequestException as error:
    print("Request error:", error)
