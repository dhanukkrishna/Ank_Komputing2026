
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]

GEOMETRY_FILE = ROOT / "outputs/3d/analytic_geometry.json"
GRAPH_FILE = ROOT / "outputs/3d/feature_graph.json"

TARGET_FACES = [11, 23, 2, 37, 38, 24, 32, 34]

with open(GEOMETRY_FILE, "r", encoding="utf-8") as f:
    geometry = json.load(f)

with open(GRAPH_FILE, "r", encoding="utf-8") as f:
    graph = json.load(f)

# Index geometry records by face ID
faces = {
    face["face_id"]: face
    for face in geometry
}

# Build an undirected adjacency dictionary
neighbors = defaultdict(set)

for pair in graph["face_adjacency"]:
    face_a, face_b = pair

    neighbors[face_a].add(face_b)
    neighbors[face_b].add(face_a)


def describe_face(face_id):
    face = faces.get(face_id)

    if face is None:
        return f"Face {face_id}: geometry record not found"

    surface = face.get("surface_type", "Unknown")
    radius = face.get("radius")
    area = face.get("area")
    centroid = face.get("centroid")
    axis_origin = face.get("axis_origin")
    axis_direction = face.get("axis_direction")

    result = (
        f"Face {face_id} | "
        f"Surface: {surface} | "
        f"Radius: {radius} | "
        f"Area: {area}"
    )

    if centroid is not None:
        result += f" | Centroid: {centroid}"

    if axis_origin is not None:
        result += f" | Axis origin: {axis_origin}"

    if axis_direction is not None:
        result += f" | Axis direction: {axis_direction}"

    return result


print("=" * 80)
print("RADIUS CANDIDATE ADJACENCY INSPECTION")
print("=" * 80)

for face_id in TARGET_FACES:
    print("\n" + "-" * 80)
    print(describe_face(face_id))

    adjacent_faces = sorted(neighbors.get(face_id, []))

    print(f"\nAdjacent face count: {len(adjacent_faces)}")

    for neighbor_id in adjacent_faces:
        print("  ", describe_face(neighbor_id))

print("\nInspection completed.")
