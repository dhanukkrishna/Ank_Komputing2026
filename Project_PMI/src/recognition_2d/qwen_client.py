import os
import json
import base64
import requests

from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("QWEN_API_URL")
API_KEY = os.getenv("QWEN_API_KEY")
MODEL = os.getenv("QWEN_MODEL")


def encode_image(image_path):

    with open(image_path, "rb") as image_file:

        encoded = base64.b64encode(
            image_file.read()
        ).decode("utf-8")

    return f"data:image/png;base64,{encoded}"


def recognize_drawing(image_path):

    if not API_URL or not API_KEY or not MODEL:
        raise ValueError("Check Qwen API configuration in .env")

    image_url = encode_image(image_path)

    prompt = """
    You are an expert mechanical engineering drawing
    interpretation system.

    Analyze the supplied engineering drawing.

    Identify:

    1. Machining features:
       - Through holes
       - Blind holes
       - Slots
       - Pockets
       - Steps
       - Chamfers
       - Fillets
       - Grooves

    2. Dimensions:
       - Diameter
       - Radius
       - Length
       - Width
       - Depth
       - Angles

    3. GD&T annotations:
       - Position
       - Flatness
       - Parallelism
       - Perpendicularity
       - Concentricity
       - Circularity

    4. Other annotations:
       - Text
       - Surface finish
       - Tolerances
       - Manufacturing notes

    5. Drawing views:
       - Front
       - Top
       - Side
       - Isometric
       - Sectional

    Return ONLY valid JSON.

    Do not invent missing dimensions.
    Use null for unknown values.
    Distinguish explicitly visible information from inferred information.

    JSON structure:

    {
      "drawing_id": "drawing_001",
      "features": [
        {
          "feature_id": "2D_F001",
          "feature_type": "through_hole",
          "view": "top_view",
          "dimensions": {
            "diameter": 15.0,
            "depth": null
          },
          "annotations": ["THROUGH ALL"],
          "confidence": 0.95
        }
      ],
      "general_annotations": [],
      "gdt_annotations": [],
      "uncertain_observations": []
    }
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

        "max_tokens": 4000
    }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    response = requests.post(
        API_URL,
        headers=headers,
        json=payload,
        timeout=180
    )

    if not response.ok:
        print("HTTP Status:", response.status_code)
        print("API Response:", response.text[:2000])
        print("Requested URL:", response.url)

        raise RuntimeError("Qwen API request failed")

    result = response.json()

    content = result["choices"][0]["message"]["content"]

    # Handle text responses that contain JSON code fences.
    if isinstance(content, list):
        content = "\n".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict)
        )

    content = content.strip()

    if content.startswith("```"):
        content = content.split("\n", 1)[1]
        content = content.rsplit("```", 1)[0]

    return json.loads(content)