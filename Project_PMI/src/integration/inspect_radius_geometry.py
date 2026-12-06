
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "outputs/3d/analytic_geometry.json"

with open(INPUT, "r", encoding="utf-8") as f:
    faces = json.load(f)

print("=" * 65)
print("3D SURFACE GEOMETRY INSPECTION")
print("=" * 65)

surface_counts = Counter(
    face.get("surface_type", "Unknown")
    for face in faces
)

print("\nSURFACE TYPE DISTRIBUTION")

for surface, count in surface_counts.items():
    print(f"{surface}: {count}")

print("\nCURVED SURFACE PARAMETERS")

for face in faces:
    surface = face.get("surface_type", "").lower()

    if surface in ("cylinder", "torus", "cone", "sphere"):
        print("\nFace ID:", face.get("face_id"))
        print("Surface:", face.get("surface_type"))
        print("Area:", face.get("area"))
        print("Radius:", face.get("radius"))
        print("Major radius:", face.get("major_radius"))
        print("Minor radius:", face.get("minor_radius"))
        print("Centroid:", face.get("centroid"))

print("\nInspection completed.")
