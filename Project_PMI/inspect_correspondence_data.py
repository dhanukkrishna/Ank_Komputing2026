import json
from collections import Counter

# Load files
with open("outputs/2d/2d_recognition.json", "r") as f:
    data_2d = json.load(f)

with open("outputs/3d/3d_recognition.json", "r") as f:
    data_3d = json.load(f)

# Unwrap 2D drawing
drawing = data_2d[0] if isinstance(data_2d, list) else data_2d

print("=" * 60)
print("1. 2D GEOMETRIC FEATURES")
print("=" * 60)

for feature in drawing.get("geometric_features", []):
    print(json.dumps(feature, indent=2))

print("\n" + "=" * 60)
print("2. 2D DIMENSIONS")
print("=" * 60)

for dimension in drawing.get("dimensions", []):
    print(json.dumps(dimension, indent=2))

print("\n" + "=" * 60)
print("3. 3D SURFACE DISTRIBUTION")
print("=" * 60)

faces = data_3d.get("faces", [])

surface_counts = Counter(
    face.get("surface_type", "unknown")
    for face in faces
)

class_counts = Counter(
    face.get("predicted_class_name", "unknown")
    for face in faces
)

print("Surface counts:", dict(surface_counts))
print("Predicted class counts:", dict(class_counts))

print("\n" + "=" * 60)
print("4. GCN CLASS SCHEMA")
print("=" * 60)

print(json.dumps(
    data_3d.get("feature_schema", {}),
    indent=2
))

print("\n" + "=" * 60)
print("5. PREDICTION PROBABILITIES")
print("=" * 60)

for face in faces[:5]:
    print(
        "Face:", face.get("face_id"),
        "Class ID:", face.get("predicted_class_id"),
        "Raw ID:", face.get("raw_class_id"),
        "Probabilities:", face.get("class_probabilities")
    )