
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRAWING_FILE = ROOT / "outputs/2d/2d_recognition.json"

with open(DRAWING_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

drawing = data[0] if isinstance(data, list) else data

print("=" * 70)
print("RADIUS DIMENSION RECORDS")
print("=" * 70)

for dimension in drawing.get("dimensions", []):
    dimension_type = str(dimension.get("type", "")).lower()
    value = str(dimension.get("value", "")).upper()

    if dimension_type == "radius" or "R" in value:
        print(json.dumps(dimension, indent=4))

print("\nInspection completed.")
