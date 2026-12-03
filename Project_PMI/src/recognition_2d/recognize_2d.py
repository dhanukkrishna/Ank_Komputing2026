
import json

from pathlib import Path

from .pdf_processor import pdf_to_images
from .image_processor import validate_image, get_image_info
from .qwen_client import recognize_drawing


# Project root: D:\ank_2026\Project_PMI
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def run_2d_recognition(input_path):

    input_path = Path(input_path).resolve()

    if not input_path.exists():
        raise FileNotFoundError(
            f"Drawing file not found: {input_path}"
        )

    output_dir = PROJECT_ROOT / "outputs" / "2d"
    rendered_dir = output_dir / "rendered"

    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Convert PDF pages into images
    if input_path.suffix.lower() == ".pdf":

        image_paths = pdf_to_images(
            input_path,
            rendered_dir
        )

    elif input_path.suffix.lower() in [".png", ".jpg", ".jpeg"]:

        image_paths = [input_path]

    else:
        raise ValueError(
            "Supported formats: PDF, PNG, JPG, JPEG"
        )

    all_results = []

    # Step 2: Recognize each drawing page
    for index, image_path in enumerate(image_paths, start=1):

        image_path = Path(image_path).resolve()

        print(f"\nProcessing drawing page {index}")
        print("Image:", image_path)

        try:

            # Validate image
            validate_image(image_path)

            image_info = get_image_info(image_path)

            print("Image information:", image_info)
            print("Sending image to Qwen Vision...")

            # AI recognition
            result = recognize_drawing(image_path)

            if not isinstance(result, dict):
                raise ValueError(
                    "Recognition result must be a JSON object"
                )

            result["page_number"] = index
            result["source_image"] = str(image_path)
            result["image_info"] = image_info
            result["status"] = "success"

            print("Page recognition successful.")

        except Exception as error:

            print("Page recognition failed:", error)

            result = {
                "page_number": index,
                "source_image": str(image_path),
                "status": "failed",
                "error": str(error)
            }

        all_results.append(result)

    # Step 3: Save JSON output
    output_path = output_dir / "2d_recognition.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            all_results,
            file,
            indent=4,
            ensure_ascii=False
        )

    successful_pages = sum(
        1 for result in all_results
        if result["status"] == "success"
    )

    failed_pages = len(all_results) - successful_pages

    print("\n")
    print("2D RECOGNITION COMPLETED")

    print("Total pages:", len(all_results))
    print("Successful pages:", successful_pages)
    print("Failed pages:", failed_pages)
    print("Output:", output_path)

    return all_results
