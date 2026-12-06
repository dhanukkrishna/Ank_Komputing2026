
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "outputs/unified/unified_pmi.json"

with open(INPUT, "r", encoding="utf-8") as f:
    data = json.load(f)

# Face IDs available in the integrated 3D model
face_ids = set(data["3d_faces"]["faces"].keys())

print("=" * 60)
print("UNIFIED PMI VALIDATION")
print("=" * 60)

print("\nANNOTATION COUNTS")

for name, records in data["annotations"].items():
    print(f"{name}: {len(records)}")

print("\n3D MODEL")
print("Total faces:", data["3d_faces"]["total_faces"])

print("\nCORRESPONDENCE VALIDATION")

total_candidates = 0
missing_faces = []

for item in data["3d_correspondences"]:
    print("\nFeature:", item["drawing_feature"])
    print("View:", item["view_id"])
    print("Status:", item["correspondence_status"])

    for candidate in item["candidates"]:
        total_candidates += 1

        candidate_ids = [
            str(face_id) for face_id in candidate["face_ids"]
        ]

        missing = [
            face_id for face_id in candidate_ids
            if face_id not in face_ids
        ]

        if missing:
            missing_faces.extend(missing)

        print(
            "  Faces:", candidate_ids,
            "| Score:", candidate["score"],
            "| Linked faces:", len(candidate["faces"])
        )

print("\nVALIDATION SUMMARY")
print("Total candidate groups:", total_candidates)
print("Missing face references:", len(missing_faces))

if missing_faces:
    print("Missing IDs:", missing_faces)
else:
    print("All candidate face references exist.")

print("\nGD&T")
for item in data["annotations"]["gdt_annotations"]:
    print(item)

print("\nDATUM REFERENCES")
for item in data["datum_references"]:
    print(item)

print("\nUNCERTAINTIES:", len(data["uncertainties"]))

print("\nValidation inspection completed.")
