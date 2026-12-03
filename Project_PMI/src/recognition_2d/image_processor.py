from PIL import Image
from pathlib import Path


def preprocess_image(image_path, max_size=2000):

    image = Image.open(image_path).convert("RGB")

    image.thumbnail((max_size, max_size))

    return image


def validate_image(image_path):

    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(path)

    try:
        Image.open(path).verify()
    except Exception as error:
        raise ValueError(
            f"Invalid image: {error}"
        )

    return True