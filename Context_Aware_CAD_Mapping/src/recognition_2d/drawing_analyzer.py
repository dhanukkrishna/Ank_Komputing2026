
import json
from pathlib import Path

from src.recognition_2d.qwen_client import QwenClient


DRAWING_PROMPT = """
You are an expert mechanical engineering drawing analysis system.

Analyze the supplied engineering drawing carefully.

EXTRACT THE FOLLOWING:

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

7. SPATIAL LOCALIZATION (VERY IMPORTANT):

For EVERY geometric feature, dimension, GD&T annotation,
text annotation and manufacturing note, estimate its
bounding box in the ORIGINAL drawing image.

Use this structure:

"bounding_box": {
    "x_min": 0,
    "y_min": 0,
    "x_max": 100,
    "y_max": 100
}

COORDINATE SYSTEM:

- Normalized integer coordinates from 0 to 1000.
- Origin (0,0) is the top-left.
- X increases towards the right.
- Y increases towards the bottom.
- 1000 represents the image width or height.
- The box must enclose the visible annotation itself.
- Do not use pixel coordinates.
- Do not use coordinates relative to a drawing view.
- Coordinates must refer to the complete original image.

LOCALIZATION RULES:

- Locate the actual printed dimension text or symbol.
- Do not place a dimension box around the entire mechanical part.
- Keep nearby annotations separate.
- For a GD&T frame, enclose the complete frame.
- For a datum symbol, enclose the symbol and its identifier.
- For manufacturing notes, enclose the corresponding text.
- For geometric features, enclose the visible feature.
- Associate each annotation with its correct drawing view.
- If the position cannot be determined reliably, return null.
- Never invent coordinates.

IDENTIFIERS:

Assign unique annotation IDs:

Geometric features: GEO_001, GEO_002...
Dimensions: DIM_001, DIM_002...
GD&T: GDT_001, GDT_002...
Text annotations: TXT_001, TXT_002...
Manufacturing notes: NOTE_001, NOTE_002...

CONFIDENCE:

- confidence: recognition confidence.
- localization_confidence: confidence in the bounding box.
- Both must be between 0 and 1.
- Use null if confidence cannot be determined.

OUTPUT:

Return ONLY valid JSON with this structure:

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

Each annotation must be a JSON object containing:
- annotation_id
- type
- value or description
- view
- confidence
- bounding_box
- localization_confidence

Preserve all original visible dimension values and symbols.

Extract only information visible in the drawing.
Never invent missing dimensions, tolerances or annotations.

Return valid JSON only.
"""


ANNOTATION_CATEGORIES = {
    "geometric_features": "GEO",
    "dimensions": "DIM",
    "gdt_annotations": "GDT",
    "text_annotations": "TXT",
    "manufacturing_notes": "NOTE"
}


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


def validate_bounding_box(box):

    if box is None:
        return None

    if not isinstance(box, dict):
        return None

    keys = ["x_min", "y_min", "x_max", "y_max"]

    try:
        coordinates = {
            key: float(box[key])
            for key in keys
        }
    except (KeyError, TypeError, ValueError):
        return None

    if not all(
        0 <= value <= 1000
        for value in coordinates.values()
    ):
        return None

    if (
        coordinates["x_min"] >= coordinates["x_max"]
        or coordinates["y_min"] >= coordinates["y_max"]
    ):
        return None

    return {
        key: round(value, 2)
        for key, value in coordinates.items()
    }


def validate_confidence(value):

    try:
        value = float(value)
    except (TypeError, ValueError):
        return None

    if not 0 <= value <= 1:
        return None

    return round(value, 4)


def process_annotations(data):

    statistics = {
        "total_annotations": 0,
        "localized_annotations": 0,
        "unlocalized_annotations": 0,
        "categories": {}
    }

    for category, prefix in ANNOTATION_CATEGORIES.items():

        annotations = data.get(category, [])

        if not isinstance(annotations, list):
            raise ValueError(
                f"{category} must be a JSON list."
            )

        category_stats = {
            "total": len(annotations),
            "localized": 0,
            "unlocalized": 0
        }

        for index, annotation in enumerate(annotations, start=1):

            if not isinstance(annotation, dict):
                raise ValueError(
                    f"Invalid annotation object in {category}, "
                    f"item {index}."
                )

            annotation.setdefault(
                "annotation_id",
                f"{prefix}_{index:03d}"
            )

            annotation["bounding_box"] = validate_bounding_box(
                annotation.get("bounding_box")
            )

            annotation["confidence"] = validate_confidence(
                annotation.get("confidence")
            )

            annotation["localization_confidence"] = (
                validate_confidence(
                    annotation.get("localization_confidence")
                )
            )

            if annotation["bounding_box"] is not None:

                annotation["localization_status"] = "localized"

                category_stats["localized"] += 1
                statistics["localized_annotations"] += 1

            else:

                annotation["localization_status"] = "unlocalized"

                category_stats["unlocalized"] += 1
                statistics["unlocalized_annotations"] += 1

            statistics["total_annotations"] += 1

        statistics["categories"][category] = category_stats

    return statistics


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

    print("Validating annotation coordinates...")

    statistics = process_annotations(result)

    result["spatial_localization_metadata"] = {
        "coordinate_system": "normalized_0_to_1000",
        "origin": "top_left",
        "bounding_box_format": "x_min_y_min_x_max_y_max",
        "statistics": statistics
    }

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

    print("Geometric features:",
          len(result["geometric_features"]))

    print("Dimensions:",
          len(result["dimensions"]))

    print("GD&T annotations:",
          len(result["gdt_annotations"]))

    print("Text annotations:",
          len(result["text_annotations"]))

    print("\nSPATIAL LOCALIZATION")

    print("Total annotations:",
          statistics["total_annotations"])

    print("Localized:",
          statistics["localized_annotations"])

    print("Unlocalized:",
          statistics["unlocalized_annotations"])

    print("\nOutput:", output_path)

    return result
