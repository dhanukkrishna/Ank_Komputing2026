
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("QWEN_API_URL")
API_KEY = os.getenv("QWEN_API_KEY")

models_url = API_URL.split("/chat/completions")[0] + "/models"

try:
    response = requests.get(
        models_url,
        headers={"Authorization": f"Bearer {API_KEY}"},
        timeout=30
    )

    print("Status:", response.status_code)
    print("Response:", response.text[:1000])

except requests.exceptions.Timeout:
    print("The server did not respond within 30 seconds.")

except requests.exceptions.RequestException as error:
    print("Connection error:", error)
