
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent
path = ROOT / "outputs" / "3d" / "analytic_geometry.json"

with open(path, "r") as f:
    faces = json.load(f)

cylinders = [
    face for face in faces
    if face.get("surface_type") == "cylinder"
]

# Group cylinders by radius (rounded to 3 decimals)
groups = defaultdict(list)

for face in cylinders:
    groups[round(face["radius"], 3)].append(face)


print("CYLINDER GROUPS")


for radius, group in sorted(groups.items()):
    print(f"\nRadius: {radius} mm | Diameter: {2 * radius} mm")
    print(f"Number of faces: {len(group)}")

    for face in group:
        print(f"""
  Face ID       : {face['face_id']}
  Area          : {face['area']:.3f}
  Centroid      : {[round(v, 3) for v in face['centroid']]}
  Axis origin   : {[round(v, 3) for v in face['axis_origin']]}
  Axis direction: {[round(v, 3) for v in face['axis_direction']]}
""")

print("TOTAL CYLINDRICAL FACES:", len(cylinders))

