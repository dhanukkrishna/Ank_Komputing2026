
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

GEOMETRY_FILE = ROOT / "outputs/3d/analytic_geometry.json"
RECOGNITION_FILE = ROOT / "outputs/3d/3d_recognition.json"
DRAWING_FILE = ROOT / "outputs/2d/2d_recognition.json"
GRAPH_FILE = ROOT / "outputs/3d/feature_graph.json"

RADIUS_TOLERANCE = 0.05
AXIS_TOLERANCE = 0.01

# Heuristic ranking weights, not calibrated probabilities.
WEIGHTS = {
    "radius": 0.30,
    "coverage": 0.50,
    "extent": 0.20,
}


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def subtract(a, b):
    return [x - y for x, y in zip(a, b)]


def cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def norm(v):
    return math.sqrt(dot(v, v))


def normalize(v):
    length = norm(v)
    if length < 1e-12:
        raise ValueError("Cannot normalize a zero-length vector.")
    return [x / length for x in v]


def same_axis(face_a, face_b):
    """Check whether two cylinders share the same infinite axis line."""
    da = normalize(face_a["axis_direction"])
    db = normalize(face_b["axis_direction"])

    if abs(dot(da, db)) < 1.0 - AXIS_TOLERANCE:
        return False

    origin_delta = subtract(
        face_a["axis_origin"],
        face_b["axis_origin"]
    )

    distance = norm(cross(origin_delta, da))
    return distance < AXIS_TOLERANCE



def group_cylinders(faces, adjacency_pairs):
    """
    Group cylindrical faces only when they:
    1. Are directly adjacent in the B-Rep face graph.
    2. Have approximately equal radii.
    3. Share the same cylindrical axis.
    """

    cylinders = {
        int(face["face_id"]): face
        for face in faces
        if (
            face.get("surface_type") == "cylinder"
            and "radius" in face
            and "axis_origin" in face
            and "axis_direction" in face
        )
    }

    # Initially, every cylindrical face belongs to its own group.
    parent = {face_id: face_id for face_id in cylinders}

    def find(face_id):
        if parent[face_id] != face_id:
            parent[face_id] = find(parent[face_id])
        return parent[face_id]

    def union(face_a, face_b):
        root_a = find(face_a)
        root_b = find(face_b)

        if root_a != root_b:
            parent[root_b] = root_a

    # Merge only geometrically compatible adjacent cylinders.
    for pair in adjacency_pairs:
        if len(pair) != 2:
            continue

        id_a, id_b = map(int, pair)

        if id_a not in cylinders or id_b not in cylinders:
            continue

        face_a = cylinders[id_a]
        face_b = cylinders[id_b]

        same_radius = abs(
            face_a["radius"] - face_b["radius"]
        ) <= RADIUS_TOLERANCE

        if same_radius and same_axis(face_a, face_b):
            union(id_a, id_b)

    # Collect connected components.
    grouped_faces = {}

    for face_id, face in cylinders.items():
        root = find(face_id)
        grouped_faces.setdefault(root, []).append(face)

    return [
        sorted(group, key=lambda face: int(face["face_id"]))
        for group in grouped_faces.values()
    ]



def extract_diameter_targets(drawing):
    targets = []

    for dimension in drawing.get("dimensions", []):
        if dimension.get("type") != "diameter":
            continue

        value = str(dimension.get("value", ""))
        cleaned = value.replace("Ã˜", "Ø").replace("∅", "Ø")

        match = re.search(r"(\d+(?:\.\d+)?)", cleaned)
        if not match:
            continue

        diameter = float(match.group(1))

        count_match = re.search(r"[xX×]\s*(\d+)", cleaned)
        expected_count = int(count_match.group(1)) if count_match else 1

        targets.append({
            "drawing_value": cleaned,
            "diameter": diameter,
            "radius": diameter / 2,
            "feature": dimension.get("feature", "unknown"),
            "expected_count": expected_count,
            "view_id": dimension.get("view_id"),
        })

    return targets


def projected_bbox_interval(bbox, axis):
    """Project all 8 axis-aligned bounding-box corners onto an axis."""
    values = []

    for x in (bbox["xmin"], bbox["xmax"]):
        for y in (bbox["ymin"], bbox["ymax"]):
            for z in (bbox["zmin"], bbox["zmax"]):
                values.append(
                    x * axis[0] + y * axis[1] + z * axis[2]
                )

    return min(values), max(values)


def merged_interval_length(intervals):
    """Calculate the union length of projected intervals."""
    if not intervals:
        return 0.0

    intervals = sorted(intervals)
    start, end = intervals[0]
    total = 0.0

    for next_start, next_end in intervals[1:]:
        if next_start <= end:
            end = max(end, next_end)
        else:
            total += end - start
            start, end = next_start, next_end

    total += end - start
    return total


def calculate_group_geometry(group, bbox_by_face):
    representative = group[0]
    axis = normalize(representative["axis_direction"])
    radius = representative["radius"]

    intervals = []
    total_area = 0.0

    for face in group:
        total_area += face["area"]

        face_id = face["face_id"]
        bbox = bbox_by_face.get(face_id)

        if bbox is not None:
            intervals.append(
                projected_bbox_interval(bbox, axis)
            )

    axial_extent = merged_interval_length(intervals)

    if axial_extent <= 1e-9:
        coverage = 0.0
    else:
        ideal_cylinder_area = 2 * math.pi * radius * axial_extent
        coverage = min(1.0, total_area / ideal_cylinder_area)

    return {
        "radius": radius,
        "diameter": 2 * radius,
        "axis_origin": representative["axis_origin"],
        "axis_direction": axis,
        "face_ids": [face["face_id"] for face in group],
        "face_count": len(group),
        "total_area": total_area,
        "axial_extent": axial_extent,
        "cylindrical_coverage": coverage,
    }


def generate_correspondences(
    drawing, faces, recognition, adjacency_pairs
):
    groups = group_cylinders(faces, adjacency_pairs)


def main():

    with open(ANALYTIC_FILE, "r", encoding="utf-8") as f:
        faces = json.load(f)

    with open(RECOGNITION_FILE, "r", encoding="utf-8") as f:
        recognition = json.load(f)

    with open(DRAWING_FILE, "r", encoding="utf-8") as f:
        drawing = json.load(f)

    with open(GRAPH_FILE, "r", encoding="utf-8") as f:
        graph = json.load(f)

    adjacency_pairs = graph["face_adjacency"]

    results = generate_correspondences(
        drawing,
        faces,
        recognition,
        adjacency_pairs
    )

    output = {
        "method": "adjacency_coaxial_radius_axial_extent_coverage",
        "score_type": "heuristic_not_probability",
        "grouping_method": "adjacency_connected_coaxial_cylinders",
        "weights": WEIGHTS,
        "total_cylindrical_groups": len(
            group_cylinders(faces, adjacency_pairs)
        ),
        "correspondences": results,
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)

    print("Correspondence analysis completed.")
    print(json.dumps(output, indent=4))


if __name__ == "__main__":
    main()
