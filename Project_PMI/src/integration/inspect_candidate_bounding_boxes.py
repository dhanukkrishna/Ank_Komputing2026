
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FILE = ROOT / "outputs/3d/3d_recognition.json"

TARGET_FACES = [1, 39, 11, 23, 24, 32, 34, 2, 38, 37]

with open(FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

face_index = {
    int(face["face_id"]): face
    for face in data["faces"]
}

print("=" * 80)
print("CANDIDATE FACE SPATIAL INSPECTION")
print("=" * 80)

for face_id in TARGET_FACES:

    face = face_index.get(face_id)

    if face is None:
        print(f"\nFace {face_id}: Not found")
        continue

    geometry = face.get("geometry", {})

    print("\n" + "-" * 80)
    print("Face ID:", face_id)
    print("Surface:", face.get("surface_type"))
    print("Predicted class:", face.get("predicted_class"))
    print("Confidence:", face.get("confidence"))
    print("Centroid:", geometry.get("centroid"))
    print("Bounding box:", geometry.get("bounding_box"))

print("\nInspection completed.")
