
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs" / "3d"


def load_json(filename):
    with open(OUTPUT_DIR / filename, "r") as f:
        return json.load(f)


recognition = load_json("3d_recognition.json")
analytic = load_json("analytic_geometry.json")

# Both files contain face records
recognition_faces = {
    face["face_id"]: face
    for face in recognition["faces"]
}

analytic_faces = {
    face["face_id"]: face
    for face in analytic
}

# Candidate faces and their neighbours
face_ids = [
    1, 39, 22, 26,
    24, 7, 8, 10, 25, 40, 53,
    32, 29, 30, 31, 41, 47,
    34, 33, 35, 36, 42, 54
]

for face_id in face_ids:

    rec = recognition_faces.get(face_id, {})
    geo = analytic_faces.get(face_id, {})

    print("\n" + "=" * 55)
    print(f"FACE ID: {face_id}")

    print("Surface type:", geo.get("surface_type"))
    print("Area:", geo.get("area"))
    print("Centroid:", geo.get("centroid"))

    # Bounding box comes from recognition JSON
    bbox = rec.get("geometry", {}).get("bounding_box")
    print("Bounding box:", bbox)

    # Cylinder-specific properties
    if geo.get("surface_type") == "cylinder":
        print("Radius:", geo.get("radius"))
        print("Axis origin:", geo.get("axis_origin"))
        print("Axis direction:", geo.get("axis_direction"))

    # Torus-specific properties
    if geo.get("surface_type") == "torus":
        print("Major radius:", geo.get("major_radius"))
        print("Minor radius:", geo.get("minor_radius"))

    print("Predicted class:", rec.get("predicted_class"))
    print("Confidence:", rec.get("confidence"))
