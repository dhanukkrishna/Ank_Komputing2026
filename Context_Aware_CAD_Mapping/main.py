
from pathlib import Path

from src.input_loader import load_drawing, load_step
from src.recognition_2d.drawing_analyzer import analyze_drawing



# PROJECT CONFIGURATION


PROJECT_ROOT = Path(__file__).resolve().parent

DRAWING_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "drawings_2d"
    / "drawing.png"
)

STEP_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "models_3d"
    / "model.STEP"
)

OUTPUT_2D = (
    PROJECT_ROOT
    / "outputs"
    / "2d"
    / "2d_annotations.json"
)



# INPUT VALIDATION



print("CONTEXT-AWARE CAD MAPPING")


if not DRAWING_PATH.exists():
    raise FileNotFoundError(DRAWING_PATH)

if not STEP_PATH.exists():
    raise FileNotFoundError(STEP_PATH)

print("\nBoth input files validated successfully.")



# STEP 1: INPUT LOADING


print("\n[STEP 1] INPUT LOADING")

drawing_info = load_drawing(DRAWING_PATH)

step_shape, step_info = load_step(STEP_PATH)

print("\nInput loading completed.")



# STEP 2: 2D DRAWING RECOGNITION


print("\n[STEP 2] 2D DRAWING RECOGNITION")

drawing_annotations = analyze_drawing(
    DRAWING_PATH,
    OUTPUT_2D
)

print("\n2D recognition completed successfully.")



# CURRENT PIPELINE STATUS



print("PIPELINE STATUS")


print("2D drawing loading       : SUCCESS")
print("3D STEP loading          : SUCCESS")
print("2D annotation extraction : SUCCESS")

print("\n2D output:", OUTPUT_2D)

print("\nNext stage:")
print("3D geometric feature extraction")
