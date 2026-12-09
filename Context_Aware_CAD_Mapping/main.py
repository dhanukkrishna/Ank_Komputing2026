
from pathlib import Path

from src.input_loader import load_drawing, load_step
from src.recognition_2d.drawing_analyzer import analyze_drawing
from src.recognition_3d.step_processor import analyze_step
from src.recognition_3d.geometry_extractor import recognize_features
from src.recognition_3d.semantic_feature_recognizer import (
    recognize_semantic_features
)
from src.recognition_3d.slot_recognizer import (
    recognize_slot_candidates
)

# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DRAWING_PATH = (
    PROJECT_ROOT / "datasets" / "drawings_2d" / "drawing.png"
)

STEP_PATH = (
    PROJECT_ROOT / "datasets" / "models_3d" / "model.STEP"
)

OUTPUT_2D = (
    PROJECT_ROOT / "outputs" / "2d" / "2d_annotations.json"
)

OUTPUT_3D = (
    PROJECT_ROOT / "outputs" / "3d" / "3d_geometry.json"
)

OUTPUT_GEOMETRIC_CANDIDATES = (
    PROJECT_ROOT / "outputs" / "3d" / "manufacturing_features.json"
)

OUTPUT_SEMANTIC_FEATURES = (
    PROJECT_ROOT / "outputs" / "3d" / "semantic_features.json"
)

OUTPUT_SLOT_CANDIDATES = (
    PROJECT_ROOT / "outputs" / "3d" / "slot_candidates.json"
)

# ============================================================
# INPUT VALIDATION
# ============================================================

print("\nCONTEXT-AWARE CAD MAPPING")

if not DRAWING_PATH.exists():
    raise FileNotFoundError(DRAWING_PATH)

if not STEP_PATH.exists():
    raise FileNotFoundError(STEP_PATH)

print("\nBoth input files validated successfully.")


# ============================================================
# STEP 1: INPUT LOADING
# ============================================================

print("\n[STEP 1] INPUT LOADING")

drawing_info = load_drawing(DRAWING_PATH)
step_shape, step_info = load_step(STEP_PATH)

print("\nInput loading completed.")


# ============================================================
# STEP 2: 2D DRAWING RECOGNITION
# ============================================================

print("\n[STEP 2] 2D DRAWING RECOGNITION")

drawing_annotations = analyze_drawing(
    DRAWING_PATH,
    OUTPUT_2D
)

print("\n2D recognition completed successfully.")


# ============================================================
# STEP 3: 3D GEOMETRIC EXTRACTION
# ============================================================

print("\n[STEP 3] 3D GEOMETRIC EXTRACTION")

geometry_data = analyze_step(
    step_shape,
    STEP_PATH,
    OUTPUT_3D
)

print("\n3D geometric extraction completed.")


# ============================================================
# STEP 4: GEOMETRIC CANDIDATE EXTRACTION
# ============================================================

print("\n[STEP 4] GEOMETRIC CANDIDATE EXTRACTION")

geometric_candidates = recognize_features(
    geometry_data,
    OUTPUT_GEOMETRIC_CANDIDATES
)

print(
    "Cylindrical candidates:",
    geometric_candidates["summary"]["cylindrical_candidate_count"]
)


# ============================================================
# STEP 5: SEMANTIC 3D FEATURE RECOGNITION
# ============================================================

print("\n[STEP 5] SEMANTIC 3D FEATURE RECOGNITION")

semantic_features = recognize_semantic_features(
    geometry_data,
    OUTPUT_SEMANTIC_FEATURES
)

print("\nRecognized semantic feature candidates:")

for feature in semantic_features["features"]:
    print(
        f"  {feature['feature_id']}: "
        f"{feature['feature_type']} | "
        f"Faces: {feature['source_face_ids']} | "
        f"Rule score: {feature['rule_match_score']}"
    )

# ============================================================
# STEP 6: SLOT RECOGNITION
# ============================================================

print("\n[STEP 6] SLOT RECOGNITION")

slot_results = recognize_slot_candidates(
    geometry_data,
    OUTPUT_SLOT_CANDIDATES
)

print("\nDetected slot/groove candidates:")

for feature in slot_results["features"]:

    print(
        f"  {feature['feature_id']} | "
        f"Faces: {feature['source_face_ids']} | "
        f"Estimated width: "
        f"{feature['parameters']['estimated_width']:.3f} | "
        f"Score: {feature['candidate_score']}"
    )

print(
    "Total slot candidates:",
    slot_results["summary"]["slot_candidate_count"]
)



# ============================================================
# PIPELINE STATUS
# ============================================================

print("\nPIPELINE STATUS")

print("2D drawing loading                  : SUCCESS")
print("3D STEP loading                     : SUCCESS")
print("2D annotation extraction            : SUCCESS")
print("3D geometric extraction             : SUCCESS")
print("Geometric candidate extraction      : SUCCESS")
print("Semantic 3D feature recognition     : SUCCESS")

print("\nOUTPUT FILES")

print("2D annotations       :", OUTPUT_2D)
print("3D geometry          :", OUTPUT_3D)
print("Geometric candidates :", OUTPUT_GEOMETRIC_CANDIDATES)
print("Semantic features    :", OUTPUT_SEMANTIC_FEATURES)
