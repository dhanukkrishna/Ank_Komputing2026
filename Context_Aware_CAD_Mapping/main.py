from pathlib import Path

DRAWING_PATH = Path(
    "datasets/drawings_2d/drawing.png"
)

STEP_PATH = Path(
    "datasets/models_3d/model.STEP"
)

VALID_IMAGE_FORMATS = {".png", ".jpg", ".jpeg"}
VALID_STEP_FORMATS = {".step", ".stp"}

assert DRAWING_PATH.suffix.lower() in VALID_IMAGE_FORMATS
assert STEP_PATH.suffix.lower() in VALID_STEP_FORMATS

assert DRAWING_PATH.exists(), "2D drawing not found"
assert STEP_PATH.exists(), "3D STEP model not found"

print("Both input files validated successfully.")


from src.input_loader import load_drawing, load_step

drawing_info = load_drawing(DRAWING_PATH)

step_shape, step_info = load_step(STEP_PATH)

print("\nINPUT LOADING COMPLETED SUCCESSFULLY")

#print("\nDrawing Info:", drawing_info)
#print("\nSTEP Model Info:", step_info)