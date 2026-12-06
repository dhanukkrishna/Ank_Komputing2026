
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRAWING_FILE = ROOT / "outputs/2d/2d_recognition.json"

with open(DRAWING_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

drawing = data[0] if isinstance(data, list) else data

print("=" * 70)
print("DRAWING VIEW DEFINITIONS")
print("=" * 70)

for view in drawing.get("views", []):
    print("\n" + "-" * 70)
    print(json.dumps(view, indent=4, ensure_ascii=False))

print("\nInspection completed.")
