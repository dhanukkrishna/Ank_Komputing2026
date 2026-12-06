
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "outputs/2d/2d_recognition.json"

with open(INPUT, "r", encoding="utf-8") as f:
    data = json.load(f)

drawing = data[0] if isinstance(data, list) else data

sections = [
    "geometric_features",
    "dimensions",
    "text_annotations",
    "gdt_annotations",
    "views",
]

for section in sections:

    print("\n" + "=" * 65)
    print(section.upper())
    print("=" * 65)

    records = drawing.get(section, [])

    for index, record in enumerate(records, start=1):

        print(f"\nRecord {index}:")
        print(json.dumps(record, indent=4, ensure_ascii=False))

