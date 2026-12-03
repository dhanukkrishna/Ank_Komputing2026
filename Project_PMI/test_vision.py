
import os
import base64
import mimetypes
import requests
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("QWEN_API_URL")
API_KEY = os.getenv("QWEN_API_KEY")
MODEL = os.getenv("QWEN_MODEL")

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

IMAGE_PATH = PROJECT_DIR / "outputs" / "2d" / "rendered" / "page_1.png"

# Check configuration
if not all([API_URL, API_KEY, MODEL]):
    raise ValueError("Check API URL, API key and model in .env")

if not IMAGE_PATH.exists():
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

# Encode image
mime_type, _ = mimetypes.guess_type(IMAGE_PATH)

with open(IMAGE_PATH, "rb") as image_file:
    image_base64 = base64.b64encode(
        image_file.read()
    ).decode("utf-8")

image_url = f"data:{mime_type};base64,{image_base64}"

# Prompt for engineering drawing interpretation
prompt = """
Analyze this engineering drawing.

Identify:
1. Number of drawing views.
2. Visible geometric features.
3. Linear and angular dimensions.
4. Diameter and radius dimensions.
5. GD&T annotations, if present.
6. Text and manufacturing notes.

Return the result as structured JSON.

Do not invent unreadable dimensions.
Use null when information cannot be identified.
"""

payload = {
    "model": MODEL,
    "messages": [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": prompt
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_url
                    }
                }
            ]
        }
    ],
    "temperature": 0.1,
    "max_tokens": 3000
}

print("Sending engineering drawing to Qwen Vision...")
print("Model:", MODEL)
print("Image:", IMAGE_PATH)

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

    print("\nHTTP Status:", response.status_code)

    response.raise_for_status()

    result = response.json()

    content = result["choices"][0]["message"]["content"]

    print("\nModel response:\n")
    print(content)

except requests.exceptions.Timeout:
    print("Request timed out. The server may be taking too long.")

except requests.exceptions.HTTPError:
    print("API error:", response.text[:2000])

except Exception as error:
    print("Error:", error)
