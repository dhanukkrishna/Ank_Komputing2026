
import requests

from config import (
    QWEN_API_URL,
    QWEN_API_KEY,
    QWEN_MODEL
)

print("QWEN API CONNECTION TEST")
print("-" * 40)

print("API URL:", QWEN_API_URL)
print("Model:", QWEN_MODEL)
print("API key loaded:", bool(QWEN_API_KEY))
print("API key length:", len(QWEN_API_KEY))

headers = {
    "Authorization": f"Bearer {QWEN_API_KEY.strip()}",
    "Content-Type": "application/json"
}

payload = {
    "model": QWEN_MODEL,
    "messages": [
        {
            "role": "user",
            "content": "Reply with OK."
        }
    ],
    "temperature": 0.1,
    "max_tokens": 20
}

try:
    response = requests.post(
        QWEN_API_URL.strip(),
        headers=headers,
        json=payload,
        timeout=60
    )

    print("\nHTTP Status:", response.status_code)

    if response.status_code == 200:
        print("SUCCESS: API authentication and request worked.")

        result = response.json()
        print("Model response:",
              result["choices"][0]["message"]["content"])

    elif response.status_code == 401:
        print("AUTHENTICATION FAILED.")
        print("Check whether your API key is valid and active.")
        print("Server response:", response.text[:1000])

    else:
        print("API REQUEST FAILED.")
        print("Server response:", response.text[:1000])

except requests.exceptions.RequestException as error:
    print("CONNECTION ERROR:", error)
