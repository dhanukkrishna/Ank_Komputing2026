import json
from pathlib import Path

from .pdf_processor import pdf_to_images
from .image_processor import validate_image
from .qwen_client import recognize_drawing


def run_2d_recognition(input_path):

    input_path = Path(input_path)

    if input_path.suffix.lower() == ".pdf":

        image_paths = pdf_to_images(
            input_path,
            "outputs/2d/rendered"
        )

    elif input_path.suffix.lower() in [".png", ".jpg", ".jpeg"]:

        image_paths = [str(input_path)]

    else:
        raise ValueError("Unsupported drawing format")

    all_results = []

    for index, image_path in enumerate(image_paths):

        print(f"Processing drawing page {index + 1}")

        validate_image(image_path)

        result = recognize_drawing(image_path)

        result["page_number"] = index + 1

        all_results.append(result)

    output_dir = Path("outputs/2d")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "2d_recognition.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            all_results,
            file,
            indent=4
        )

    print(f"2D recognition saved: {output_path}")

    return all_results