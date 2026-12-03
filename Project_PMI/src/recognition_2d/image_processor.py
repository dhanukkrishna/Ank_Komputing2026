
from pathlib import Path
from PIL import Image
from io import BytesIO
import base64


def validate_image(image_path):
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    try:
        with Image.open(image_path) as image:
            image.verify()

    except Exception as error:
        raise ValueError(
            f"Invalid image: {error}"
        )

    return True


def get_image_info(image_path):
    image_path = Path(image_path)

    with Image.open(image_path) as image:
        return {
            "filename": image_path.name,
            "width": image.width,
            "height": image.height,
            "format": image.format,
            "mode": image.mode
        }


def encode_image(image_path):

    with Image.open(image_path) as image:

        image = image.convert("RGB")
        image.thumbnail((1600, 1600))

        buffer = BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=85,
            optimize=True
        )

        encoded = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

    return f"data:image/jpeg;base64,{encoded}"
