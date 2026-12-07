
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

with open(ROOT / "outputs/3d/feature_graph.json", "r") as f:
    graph = json.load(f)

adjacencies = graph["face_adjacency"]

candidate_groups = {
    "mounting_hole_1": [3, 21],
    "mounting_hole_2": [4, 20],
    "mounting_hole_3": [5, 19],
    "central_boss": [6],
    "boss_bore": [1, 39],
    "other_radius_10_faces": [24, 32, 34]
}

# Convert zero-based graph indices to face IDs.
# Verify this convention against your STEP processor.
adjacency_set = {
    tuple(sorted((int(a) + 1, int(b) + 1)))
    for a, b in adjacencies
}


print("CANDIDATE FACE ADJACENCY")


for name, face_ids in candidate_groups.items():

    print(f"\n{name}: {face_ids}")

    for face_id in face_ids:
        neighbors = sorted({
            b if a == face_id else a
            for a, b in adjacency_set
            if a == face_id or b == face_id
        })

        print(f"  Face {face_id} neighbors: {neighbors}")

    if len(face_ids) > 1:
        connected = all(
            tuple(sorted((face_ids[i], face_ids[j])))
            in adjacency_set
            for i in range(len(face_ids))
            for j in range(i + 1, len(face_ids))
        )

        print("  Directly connected:", connected)
