import json
from pathlib import Path

file_path = Path("outputs/3d/3d_recognition.json")

with open(file_path, "r") as f:
    data = json.load(f)

print("TOP-LEVEL KEYS:")
print(list(data.keys()))

print("\nLIST STRUCTURES:")
for key, value in data.items():
    if isinstance(value, list):
        print(f"\n{key}: {len(value)} entries")
        if any(word in key.lower() for word in ["adj", "edge", "connect"]):
            print("Sample:", value[:5])
        elif "face" in key.lower():
            print("Sample:", value[:2])