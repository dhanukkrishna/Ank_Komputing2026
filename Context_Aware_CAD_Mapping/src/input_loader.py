
from pathlib import Path

from PIL import Image
from OCP.STEPControl import STEPControl_Reader
from OCP.IFSelect import IFSelect_RetDone


def load_drawing(path: Path):
    """Load and inspect a 2D engineering drawing."""

    with Image.open(path) as image:
        image.load()

        metadata = {
            "file_name": path.name,
            "format": image.format,
            "width": image.width,
            "height": image.height,
            "mode": image.mode
        }

    print("\n2D DRAWING LOADED")
    print(metadata)

    return metadata


def load_step(path: Path):
    """Read a STEP model using OpenCascade."""

    reader = STEPControl_Reader()

    status = reader.ReadFile(str(path))

    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read STEP file: {path}")

    transferred = reader.TransferRoots()

    if transferred == 0:
        raise RuntimeError("No STEP model geometry could be transferred.")

    shape = reader.OneShape()

    if shape.IsNull():
        raise RuntimeError("STEP file contains a null shape.")

    metadata = {
        "file_name": path.name,
        "transferred_roots": transferred,
        "is_null": shape.IsNull()
    }

    print("\n3D STEP MODEL LOADED")
    print(metadata)

    return shape, metadata
