import requests
import base64
from pathlib import Path

from config import (
    QWEN_API_URL,
    QWEN_API_KEY,
    QWEN_MODEL
)


class QwenClient:

    def __init__(self):
        self.url = QWEN_API_URL
        self.api_key = QWEN_API_KEY
        self.model = QWEN_MODEL

    def analyze_image(self, image_path, prompt):

        image_path = Path(image_path)

        with open(image_path, "rb") as f:
            image_data = base64.b64encode(
                f.read()
            ).decode("utf-8")

        payload = {
            "model": self.model,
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
                                "url": (
                                    f"data:image/png;base64,"
                                    f"{image_data}"
                                )
                            }
                        }
                    ]
                }
            ],
            "temperature": 0.1
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        response = requests.post(
            self.url,
            headers=headers,
            json=payload,
            timeout=180
        )

        if not response.ok:
            print("\nQWEN API REQUEST FAILED")
            print("HTTP status:", response.status_code)
            print("Endpoint:", self.url)
            print("Model:", self.model)
            print("Server response:", response.text[:5000])

        response.raise_for_status()

        response.raise_for_status()

        result = response.json()

        return result["choices"][0]["message"]["content"]