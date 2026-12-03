
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("QWEN_API_URL")
API_KEY = os.getenv("QWEN_API_KEY")

# Derive the models endpoint from the chat endpoint
base_url = API_URL.split("/chat/completions")[0]
models_url = base_url + "/models"

headers = {
    "Authorization": f"Bearer {API_KEY}"
}

print("Checking available models...")

response = requests.get(
    models_url,
    headers=headers,
    timeout=30
)

print("HTTP Status:", response.status_code)

if response.ok:

    data = response.json()

    print("\nAvailable models:\n")

    for model in data.get("data", []):
        print("-", model.get("id"))

else:
    print("Could not retrieve models.")
    print(response.text[:2000])
