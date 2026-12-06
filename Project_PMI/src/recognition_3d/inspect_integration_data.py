
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FILES = {
    "DRAWING": ROOT / "outputs/2d/2d_recognition.json",
    "CORRESPONDENCE": ROOT / "outputs/unified/correspondence_candidates.json",
}


def inspect_structure(data, name, depth=0):
    indent = "  " * depth

    if isinstance(data, dict):

        print(indent + "Dictionary keys:", list(data.keys()))

        for key, value in data.items():

            if isinstance(value, (dict, list)):
                print(f"\n{indent}FIELD: {key}")
                inspect_structure(value, name, depth + 1)

            else:
                print(f"{indent}{key}: {value}")

    elif isinstance(data, list):

        print(indent + f"List length: {len(data)}")

        for index, item in enumerate(data[:3]):

            print(f"\n{indent}ITEM {index + 1}:")
            inspect_structure(item, name, depth + 1)

        if len(data) > 3:
            print(indent + f"... {len(data) - 3} more items")

    else:
        print(indent + str(data))


for name, path in FILES.items():

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    if not path.exists():
        print("FILE NOT FOUND:", path)
        continue

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    inspect_structure(data, name)
