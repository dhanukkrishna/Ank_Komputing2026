
import os
import json
import requests

from dotenv import load_dotenv
from pathlib import Path

from .image_processor import encode_image

# Load API configuration from project .env
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

API_URL = os.getenv("QWEN_API_URL")
API_KEY = os.getenv("QWEN_API_KEY")
MODEL = os.getenv("QWEN_MODEL")


def extract_json(content):
    """Extract JSON from the model response."""

    if isinstance(content, list):
        content = "\n".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict)
        )

    content = content.strip()

    # Remove Markdown code fences
    if content.startswith("```"):
        content = content.split("\n", 1)[-1]
        content = content.rsplit("```", 1)[0]

    start = content.find("{")
    end = content.rfind("}")

    if start == -1 or end == -1:
        raise ValueError(
            "No valid JSON object found in Qwen response"
        )

    return json.loads(content[start:end + 1])


def recognize_drawing(image_path):

    if not API_URL or not API_KEY or not MODEL:
        raise ValueError(
            "Missing Qwen API configuration. "
            "Check QWEN_API_URL, QWEN_API_KEY and QWEN_MODEL in .env"
        )

    image_data = encode_image(image_path)

    
    prompt = """
Analyze this mechanical engineering drawing and extract its information.

Return one complete, valid JSON object with these keys:

1. drawing_metadata
2. views
3. geometric_features
4. dimensions
5. gdt_annotations
6. text_annotations
7. manufacturing_notes
8. uncertainties

Requirements:
- Extract only information visible in the drawing.
- Preserve original dimension values, units, symbols and text.
- Identify which drawing view contains each feature or dimension.
- Include GD&T symbols and datum references where readable.
- Distinguish observed information from inferred interpretations.
- Use null for unreadable or unavailable values.
- Keep descriptions concise.
- Do not repeat information unnecessarily.
- Do not invent dimensions or tolerances.
- Return complete JSON only. No Markdown or explanations.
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
        "max_tokens": 4000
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
            timeout=(15, 180)
        )

        print("Qwen HTTP status:", response.status_code)

        if not response.ok:
          print("Qwen API error details:")
          print(response.text[:1500])

        response.raise_for_status()

        result = response.json()

        choice = result["choices"][0]

        print("Finish reason:", choice.get("finish_reason"))

        content = choice["message"]["content"]

        print("\n RAW QWEN RESPONSE ")
        print(content)
        print("\n END RAW RESPONSE ")

        return extract_json(content)

        
        # content = result["choices"][0]["message"]["content"]

        #return extract_json(content)

    except requests.exceptions.RequestException as error:
        print("Qwen API request error:", error)
        raise RuntimeError(
            "Qwen API request failed"
        ) from error

    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(
            f"Unexpected Qwen API response format: {error}"
        ) from error
