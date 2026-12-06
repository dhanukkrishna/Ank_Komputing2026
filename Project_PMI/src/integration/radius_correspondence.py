
import json
import math
from pathlib import Path
from collections import defaultdict


# ---------------------------------------------------------
# PATHS AND SETTINGS
# ---------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[2]

DRAWING_FILE = PROJECT_DIR / "outputs/2d/2d_recognition.json"
GEOMETRY_FILE = PROJECT_DIR / "outputs/3d/analytic_geometry.json"
GRAPH_FILE = PROJECT_DIR / "outputs/3d/feature_graph.json"
RECOGNITION_FILE = PROJECT_DIR / "outputs/3d/3d_recognition.json"

OUTPUT_DIR = PROJECT_DIR / "outputs/unified"
OUTPUT_FILE = OUTPUT_DIR / "radius_correspondence_candidates.json"

RADIUS_TOLERANCE = 0.05
AXIS_PARALLEL_TOLERANCE = 0.98
COAXIAL_DISTANCE_TOLERANCE = 1e-3

# Inferred from the current Wall Bracket STEP coordinate system.
# These are hypotheses to validate, not universal projection rules.
VIEW_AXIS = {
    "V1": [0.0, 0.0, 1.0],
    "V2": [1.0, 0.0, 0.0],
    "V3": [0.0, 1.0, 0.0],
}


# ---------------------------------------------------------
# BASIC UTILITIES
# ---------------------------------------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def normalize(vector):
    magnitude = math.sqrt(sum(value * value for value in vector))

    if magnitude == 0:
        return None

    return [value / magnitude for value in vector]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def vector_distance(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def axes_are_parallel(axis_a, axis_b):
    a = normalize(axis_a)
    b = normalize(axis_b)

    if a is None or b is None:
        return False

    # Absolute value allows opposite axis directions.
    return abs(dot(a, b)) >= AXIS_PARALLEL_TOLERANCE


def axis_line_distance(origin_a, direction_a, origin_b):
    """
    Shortest distance between two parallel axis lines.
    """
    direction = normalize(direction_a)

    if direction is None:
        return float("inf")

    difference = [
        origin_b[i] - origin_a[i]
        for i in range(3)
    ]

    perpendicular = cross(difference, direction)

    return math.sqrt(sum(value ** 2 for value in perpendicular))


# ---------------------------------------------------------
# INPUT NORMALIZATION
# ---------------------------------------------------------

def get_drawing_object(data):
    if isinstance(data, list):
        if not data:
            raise ValueError("The drawing JSON list is empty.")
        return data[0]

    return data


def extract_radius_dimensions(drawing):
    dimensions = drawing.get("dimensions", [])
    radius_dimensions = []

    for dimension in dimensions:
        value = str(dimension.get("value", "")).strip().upper()

        if dimension.get("type") != "radius":
            continue

        if not value.startswith("R"):
            continue

        try:
            radius = float(value[1:].replace("MM", "").strip())
        except ValueError:
            print(f"Skipping radius dimension with invalid value: {value}")
            continue

        radius_dimensions.append({
            "annotation_id": dimension.get(
                "id",
                dimension.get("dimension_id")
            ),
            "view_id": dimension.get("view_id"),
            "value": value,
            "radius": radius,
            "feature": dimension.get("feature"),
            "source_annotation": dimension,
        })

    return radius_dimensions


# ---------------------------------------------------------
# GEOMETRY INDEX
# ---------------------------------------------------------

def build_face_index(geometry_data):
    if isinstance(geometry_data, list):
        faces = geometry_data
    else:
        faces = geometry_data.get("faces", [])

    return {
        int(face["face_id"]): face
        for face in faces
        if "face_id" in face
    }


def build_adjacency(graph_data):
    adjacency = defaultdict(set)

    for pair in graph_data.get("face_adjacency", []):
        if len(pair) != 2:
            continue

        a, b = map(int, pair)

        adjacency[a].add(b)
        adjacency[b].add(a)

    return adjacency


# ---------------------------------------------------------
# CYLINDRICAL FACE GROUPING
# ---------------------------------------------------------

def is_cylinder(face):
    return str(face.get("surface_type", "")).lower() == "cylinder"


def get_radius(face):
    try:
        return float(face["radius"])
    except (KeyError, TypeError, ValueError):
        return None


def same_radius(face_a, face_b):
    radius_a = get_radius(face_a)
    radius_b = get_radius(face_b)

    if radius_a is None or radius_b is None:
        return False

    return abs(radius_a - radius_b) <= RADIUS_TOLERANCE


def connected_cylinder_groups(face_index, adjacency):
    """
    Find connected components of cylindrical faces having
    approximately the same radius and a common axis line.
    """
    cylinder_ids = {
        face_id
        for face_id, face in face_index.items()
        if is_cylinder(face)
    }

    visited = set()
    groups = []

    for start_id in sorted(cylinder_ids):
        if start_id in visited:
            continue

        start_face = face_index[start_id]
        start_radius = get_radius(start_face)

        if start_radius is None:
            visited.add(start_id)
            continue

        group = []
        stack = [start_id]
        visited.add(start_id)

        while stack:
            current_id = stack.pop()
            current_face = face_index[current_id]
            group.append(current_id)

            current_origin = current_face.get("axis_origin")
            current_direction = current_face.get("axis_direction")

            if current_origin is None or current_direction is None:
                continue

            for neighbor_id in adjacency.get(current_id, set()):
                if neighbor_id in visited:
                    continue

                neighbor = face_index.get(neighbor_id)

                if neighbor is None or not is_cylinder(neighbor):
                    continue

                if not same_radius(start_face, neighbor):
                    continue

                neighbor_origin = neighbor.get("axis_origin")
                neighbor_direction = neighbor.get("axis_direction")

                if neighbor_origin is None or neighbor_direction is None:
                    continue

                if not axes_are_parallel(
                    current_direction,
                    neighbor_direction
                ):
                    continue

                distance = axis_line_distance(
                    current_origin,
                    current_direction,
                    neighbor_origin
                )

                if distance <= COAXIAL_DISTANCE_TOLERANCE:
                    visited.add(neighbor_id)
                    stack.append(neighbor_id)

        groups.append(sorted(group))

    return groups


# ---------------------------------------------------------
# VIEW AND AXIS FILTERING
# ---------------------------------------------------------

def group_axis(face_ids, face_index):
    """
    Get a representative axis from a cylindrical face group.
    """
    face = face_index[face_ids[0]]

    return {
        "origin": face.get("axis_origin"),
        "direction": face.get("axis_direction"),
    }


def group_matches_view(face_ids, face_index, view_id):
    expected_axis = VIEW_AXIS.get(view_id)

    if expected_axis is None:
        return False

    axis = group_axis(face_ids, face_index)
    direction = axis.get("direction")

    if direction is None:
        return False

    return axes_are_parallel(direction, expected_axis)


def group_matches_radius(face_ids, face_index, expected_radius):
    for face_id in face_ids:
        radius = get_radius(face_index[face_id])

        if radius is not None and abs(radius - expected_radius) <= RADIUS_TOLERANCE:
            return True

    return False


# ---------------------------------------------------------
# BOSS AXIS AND FILLET EXCLUSION
# ---------------------------------------------------------

def derive_boss_axis(groups, face_index):
    """
    Derive the V3 boss axis from the R20 cylindrical groups.
    """
    boss_groups = [
        group for group in groups
        if group_matches_radius(group, face_index, 20.0)
        and group_matches_view(group, face_index, "V3")
    ]

    if not boss_groups:
        return None

    first_axis = group_axis(boss_groups[0], face_index)

    return {
        "origin": first_axis["origin"],
        "direction": first_axis["direction"],
        "source_groups": boss_groups,
    }


def is_coaxial_with_boss(face_ids, face_index, boss_axis):
    if boss_axis is None:
        return False

    axis = group_axis(face_ids, face_index)

    origin = axis.get("origin")
    direction = axis.get("direction")

    if origin is None or direction is None:
        return False

    if not axes_are_parallel(direction, boss_axis["direction"]):
        return False

    distance = axis_line_distance(
        boss_axis["origin"],
        boss_axis["direction"],
        origin
    )

    return distance <= COAXIAL_DISTANCE_TOLERANCE


# ---------------------------------------------------------
# CANDIDATE DETAILS
# ---------------------------------------------------------

def candidate_details(face_ids, face_index):
    faces = [face_index[face_id] for face_id in face_ids]

    radii = [
        get_radius(face)
        for face in faces
        if get_radius(face) is not None
    ]

    areas = [
        float(face.get("area", 0.0))
        for face in faces
    ]

    return {
        "face_ids": face_ids,
        "radius_values": radii,
        "mean_radius": (
            sum(radii) / len(radii) if radii else None
        ),
        "total_area": sum(areas),
        "axis": group_axis(face_ids, face_index),
    }


# ---------------------------------------------------------
# PROJECTED FEATURE GROUPING
# ---------------------------------------------------------

def same_axis_line(group_a, group_b, face_index):
    axis_a = group_axis(group_a, face_index)
    axis_b = group_axis(group_b, face_index)

    if not axes_are_parallel(
        axis_a["direction"],
        axis_b["direction"]
    ):
        return False

    distance = axis_line_distance(
        axis_a["origin"],
        axis_a["direction"],
        axis_b["origin"]
    )

    return distance <= COAXIAL_DISTANCE_TOLERANCE


def make_projected_candidate(groups, face_index):
    """
    Combine disconnected coaxial surface groups into one
    projected feature candidate while preserving the groups.
    """
    all_face_ids = sorted({
        face_id
        for group in groups
        for face_id in group
    })

    details = candidate_details(all_face_ids, face_index)

    details["connected_surface_groups"] = groups
    details["candidate_type"] = "projected_feature"
    details["interpretation"] = (
        "Separate coaxial cylindrical surface groups are "
        "combined as one projected geometric feature candidate."
    )

    return details


# ---------------------------------------------------------
# MATCHING
# ---------------------------------------------------------

def match_radius_dimension(
    dimension,
    groups,
    face_index,
    boss_axis
):
    radius = dimension["radius"]
    view_id = dimension["view_id"]

    view_groups = [
        group for group in groups
        if group_matches_view(group, face_index, view_id)
        and group_matches_radius(group, face_index, radius)
    ]

    exclusion_evidence = []

    # Exclude the boss bore from V3 R10 fillet candidates.
    if view_id == "V3" and abs(radius - 10.0) <= RADIUS_TOLERANCE:
        retained = []

        for group in view_groups:
            if is_coaxial_with_boss(group, face_index, boss_axis):
                exclusion_evidence.append({
                    "face_ids": group,
                    "reason": "coaxial_with_boss_axis",
                })
            else:
                retained.append(group)

        view_groups = retained

    # R20 V3: combine disconnected coaxial groups into
    # one projected boss candidate.
    if view_id == "V3" and abs(radius - 20.0) <= RADIUS_TOLERANCE:
        projected_groups = []

        for group in view_groups:
            inserted = False

            for existing in projected_groups:
                if same_axis_line(group, existing[0], face_index):
                    existing.append(group)
                    inserted = True
                    break

            if not inserted:
                projected_groups.append([group])

        candidates = [
            make_projected_candidate(
                projected_group,
                face_index
            )
            for projected_group in projected_groups
        ]

    else:
        candidates = [
            candidate_details(group, face_index)
            for group in view_groups
        ]

    # Determine status without inventing confidence scores.
    if not candidates:
        status = "unmatched"

    elif (
        view_id == "V3"
        and abs(radius - 10.0) <= RADIUS_TOLERANCE
        and len(candidates) == 2
    ):
        status = "geometric_pair_unresolved_semantics"

    elif len(candidates) == 1:
        status = "single_geometric_candidate"

    else:
        status = "multiple_geometric_candidates"

    return {
        "annotation_id": dimension["annotation_id"],
        "view_id": view_id,
        "drawing_value": dimension["value"],
        "expected_radius": radius,
        "drawing_feature_description": dimension["feature"],
        "status": status,
        "matching_method": [
            "radius_value",
            "view_axis_compatibility",
            "cylindrical_surface_grouping",
            "coaxial_axis_analysis",
        ],
        "candidates": candidates,
        "excluded_candidates": exclusion_evidence,
        "semantic_assignment": (
            "unresolved"
            if status == "geometric_pair_unresolved_semantics"
            else "not_established"
        ),
        "score_interpretation": (
            "No probability or calibrated confidence is assigned."
        ),
    }


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    print("Loading input files...")

    drawing_data = load_json(DRAWING_FILE)
    geometry_data = load_json(GEOMETRY_FILE)
    graph_data = load_json(GRAPH_FILE)

    drawing = get_drawing_object(drawing_data)

    face_index = build_face_index(geometry_data)
    adjacency = build_adjacency(graph_data)

    dimensions = extract_radius_dimensions(drawing)

    groups = connected_cylinder_groups(
        face_index,
        adjacency
    )

    boss_axis = derive_boss_axis(groups, face_index)

    print(f"3D faces loaded: {len(face_index)}")
    print(f"Cylindrical surface groups: {len(groups)}")
    print(f"Radius annotations found: {len(dimensions)}")

    results = []

    for dimension in dimensions:
        result = match_radius_dimension(
            dimension,
            groups,
            face_index,
            boss_axis
        )

        results.append(result)

        print(
            f'{result["drawing_value"]} '
            f'({result["view_id"]}): '
            f'{result["status"]}'
        )

        for candidate in result["candidates"]:
            print(
                "   Candidate faces:",
                candidate["face_ids"]
            )

    output = {
        "project": drawing.get("drawing_metadata", {}).get(
            "title",
            "Unknown Project"
        ),
        "method": "orientation_aware_radius_correspondence",
        "view_axis_assumptions": VIEW_AXIS,
        "axis_assumptions_note": (
            "View axes are inferred from the current STEP coordinate "
            "system and must be validated against drawing projection."
        ),
        "boss_axis": boss_axis,
        "summary": {
            "radius_annotations": len(dimensions),
            "matched_annotations": sum(
                item["status"] != "unmatched"
                for item in results
            ),
            "unmatched_annotations": sum(
                item["status"] == "unmatched"
                for item in results
            ),
        },
        "correspondences": results,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nRadius correspondence completed.")
    print(f"Output saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
