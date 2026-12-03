import fitz
import pymupdf
from pathlib import Path


def pdf_to_images(pdf_path, output_dir, dpi=250):

    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    document = fitz.open(pdf_path)

    image_paths = []

    for page_number, page in enumerate(document):

        pixmap = page.get_pixmap(
            dpi=dpi,
            alpha=False
        )

        image_path = output_dir / f"page_{page_number + 1}.png"

        pixmap.save(image_path)

        image_paths.append(str(image_path))

    document.close()

    return image_paths


if __name__ == "__main__":

    images = pdf_to_images(
    r"D:\ank_2026\Project_PMI\datasets\drawings_2d\wall bracket 2d drawing.pdf",
    r"D:\ank_2026\Project_PMI\outputs\2d\rendered"
)
    print("Generated images:")

    for image in images:
        print(image)