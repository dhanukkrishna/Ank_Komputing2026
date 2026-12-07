
import os
import json
import requests

from dotenv import load_dotenv
from pathlib import Path

from .image_processor import encode_image

# Load API configuration
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

API_URL = os.getenv("QWEN_API_URL")
API_KEY = os.getenv("QWEN_API_KEY")
MODEL = os.getenv("QWEN_MODEL")


def extract_json(content):
    """Extract and validate JSON from model response."""

    if isinstance(content, list):
        content = "\n".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict)
        )

    content = content.strip()

    if content.startswith("```"):
        content = content.split("\n", 1)[-1]
        content = content.rsplit("```", 1)[0]

    start = content.find("{")
    end = content.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("No JSON object found in model response.")

    try:
        return json.loads(content[start:end + 1])
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Model returned incomplete or invalid JSON: {error}"
        ) from error


def recognize_drawing(image_path):

    if not API_URL or not API_KEY or not MODEL:
        raise ValueError(
            "Missing Qwen API configuration. Check your .env file."
        )

    image_data = encode_image(image_path)

    prompt = """
Analyze this mechanical engineering drawing.

Return one complete, valid JSON object with exactly these keys:

{
  "drawing_metadata": {},
  "views": [],
  "geometric_features": [],
  "dimensions": [],
  "gdt_annotations": [],
  "text_annotations": [],
  "manufacturing_notes": [],
  "uncertainties": []
}

Requirements:

- Extract only information visible in the drawing.
- Preserve original dimension values, symbols and units.
- Identify the drawing view for each annotation.
- Extract GD&T symbols and datum references.
- Do not invent missing dimensions or tolerances.
- Use null for unreadable values.
- Keep descriptions concise.
- Avoid duplicate annotations.
- Distinguish observed information from inferred interpretations.
- Return complete JSON only.
- Do not include Markdown or explanations.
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
                            "url": image_data
                        }
                    }
                ]
            }
        ],
        "temperature": 0.1,
        "max_tokens": 8192
    }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    try:
        response = requests.post(
            API_URL,
            headers=headers,
            json=payload,
            timeout=(20, 600)
        )

        print("Qwen HTTP status:", response.status_code)

        if not response.ok:
            print("Qwen API error:", response.text[:1500])

        response.raise_for_status()

        result = response.json()
        choice = result["choices"][0]

        finish_reason = choice.get("finish_reason")
        print("Finish reason:", finish_reason)

        content = choice["message"]["content"]

        print("\nRAW QWEN RESPONSE")
        print(content)
        print("\nEND RAW RESPONSE")

        if finish_reason == "length":
            raise ValueError(
                "Model output was truncated. "
                "Increase the supported output-token limit "
                "or split drawing recognition into smaller tasks."
            )

        return extract_json(content)

    except requests.exceptions.RequestException as error:
        print("Qwen API request error:", error)
        raise RuntimeError(
            "Qwen API request failed"
        ) from error
