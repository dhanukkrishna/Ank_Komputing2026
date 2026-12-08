
import json
from pathlib import Path

from src.recognition_2d.qwen_client import QwenClient


DRAWING_PROMPT = """
You are an expert mechanical engineering drawing analysis system.

Analyze the supplied engineering drawing carefully.

Extract the following information:

1. Drawing metadata:
   - Part name
   - Material
   - Units
   - Scale
   - Projection method

2. Drawing views:
   - Front view
   - Top view
   - Side view
   - Isometric view
   - Other visible views

3. Geometric features:
   - Holes
   - Slots
   - Cylinders
   - Pockets
   - Bosses
   - Fillets
   - Chamfers
   - Other identifiable features

4. Dimensions:
   - Linear dimensions
   - Diameter dimensions
   - Radius dimensions
   - Angular dimensions
   - Tolerances

5. GD&T:
   - Feature control frames
   - Position
   - Flatness
   - Parallelism
   - Perpendicularity
   - Concentricity
   - Datum references

6. Text annotations:
   - Manufacturing notes
   - Surface finish
   - Material specifications
   - General tolerances

Return ONLY one valid JSON object with this structure:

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

IMPORTANT:

- Extract only information visible in the drawing.
- Never invent missing dimensions.
- Preserve original units and symbols.
- Associate each annotation with its drawing view when possible.
- Include a confidence value between 0 and 1 for extracted records.
- Use null for unreadable or unavailable values.
- Preserve the original dimension text.
- Distinguish observed information from inferred interpretations.
- Return valid JSON only.
"""


def extract_json(response):

    if isinstance(response, list):
        response = "\n".join(
            item.get("text", "")
            for item in response
            if isinstance(item, dict)
        )

    if not isinstance(response, str):
        raise ValueError("Unexpected Qwen response format.")

    response = response.strip()

    # Remove Markdown code fences if present
    if response.startswith("```"):
        response = response.split("\n", 1)[-1]
        response = response.rsplit("```", 1)[0]

    start = response.find("{")
    end = response.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("No JSON object found in Qwen response.")

    try:
        data = json.loads(response[start:end + 1])
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON returned by Qwen: {error}"
        ) from error

    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")

    required_keys = [
        "drawing_metadata",
        "views",
        "geometric_features",
        "dimensions",
        "gdt_annotations",
        "text_annotations",
        "manufacturing_notes",
        "uncertainties"
    ]

    missing = [
        key for key in required_keys
        if key not in data
    ]

    if missing:
        raise ValueError(
            f"Missing required JSON fields: {missing}"
        )

    return data


def analyze_drawing(image_path, output_path):

    image_path = Path(image_path).resolve()
    output_path = Path(output_path).resolve()

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    print("\nSTARTING 2D DRAWING RECOGNITION")

    client = QwenClient()

    print("Sending drawing to Qwen Vision...")

    raw_response = client.analyze_image(
        image_path,
        DRAWING_PROMPT
    )

    print("Qwen response received.")

    result = extract_json(raw_response)

    result["processing_metadata"] = {
        "source_file": image_path.name,
        "recognition_model": client.model,
        "recognition_status": "success"
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n2D RECOGNITION COMPLETED")
    print("Dimensions:", len(result["dimensions"]))
    print("Geometric features:", len(result["geometric_features"]))
    print("GD&T annotations:", len(result["gdt_annotations"]))
    print("Output:", output_path)

    return result
