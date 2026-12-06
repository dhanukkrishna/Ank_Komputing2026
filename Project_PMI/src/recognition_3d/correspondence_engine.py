
import json
import math
import re
from pathlib import Path


# ============================================================
# 1. FILE PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

GEOMETRY_FILE = ROOT / "outputs/3d/analytic_geometry.json"
RECOGNITION_FILE = ROOT / "outputs/3d/3d_recognition.json"
DRAWING_FILE = ROOT / "outputs/2d/2d_recognition.json"
GRAPH_FILE = ROOT / "outputs/3d/feature_graph.json"

OUTPUT_FILE = ROOT / "outputs/unified/correspondence_candidates.json"


# ============================================================
# 2. CONFIGURATION
# ============================================================

RADIUS_TOLERANCE = 0.05
AXIS_TOLERANCE = 0.01

# Heuristic weights: these are NOT calibrated probabilities.
WEIGHTS = {
    "radius": 0.30,
    "coverage": 0.50,
    "extent": 0.20,
}


# ============================================================
# 3. VECTOR GEOMETRY FUNCTIONS
# ============================================================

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
    """
    Check whether two cylinders share the same infinite axis line.

    Direction vectors may point in opposite directions.
    """

    da = normalize(face_a["axis_direction"])
    db = normalize(face_b["axis_direction"])

    direction_similarity = abs(dot(da, db))

    if direction_similarity < 1.0 - AXIS_TOLERANCE:
        return False

    origin_delta = subtract(
        face_a["axis_origin"],
        face_b["axis_origin"]
    )

    distance = norm(cross(origin_delta, da))

    return distance < AXIS_TOLERANCE


# ============================================================
# 4. BOUNDING BOX AND AXIAL EXTENT
# ============================================================

def get_bbox_corners(bbox):
    """
    Convert a bounding box into its eight corner points.

    Supported formats include:
        {
            "xmin": ..., "xmax": ...,
            "ymin": ..., "ymax": ...,
            "zmin": ..., "zmax": ...
        }

    Or:
        {
            "min": [x, y, z],
            "max": [x, y, z]
        }
    """

    if not bbox:
        return []

    if "min" in bbox and "max" in bbox:
        minimum = bbox["min"]
        maximum = bbox["max"]

        xmin, ymin, zmin = minimum
        xmax, ymax, zmax = maximum

    else:
        keys = {
            "x": ("xmin", "xmax"),
            "y": ("ymin", "ymax"),
            "z": ("zmin", "zmax"),
        }

        values = {}

        for axis, (min_key, max_key) in keys.items():
            if min_key in bbox and max_key in bbox:
                values[axis] = (
                    bbox[min_key],
                    bbox[max_key]
                )
            else:
                return []

        xmin, xmax = values["x"]
        ymin, ymax = values["y"]
        zmin, zmax = values["z"]

    return [
        [x, y, z]
        for x in (xmin, xmax)
        for y in (ymin, ymax)
        for z in (zmin, zmax)
    ]


def get_face_bbox(face, recognition_faces):
    """
    Get the bounding box from the recognition JSON.
    """

    face_id = int(face["face_id"])

    recognition_face = recognition_faces.get(face_id, {})

    geometry = recognition_face.get("geometry", {})

    return geometry.get("bounding_box")


def projected_bbox_interval(bbox, axis):
    """
    Project all eight bounding-box corners onto a cylinder axis.
    """

    corners = get_bbox_corners(bbox)

    if not corners:
        return None

    projections = [
        dot(point, axis)
        for point in corners
    ]

    return min(projections), max(projections)


def merged_interval_length(intervals):
    """
    Calculate the union length of projected intervals.

    This avoids double-counting overlapping face intervals.
    """

    intervals = [
        interval
        for interval in intervals
        if interval is not None
    ]

    if not intervals:
        return 0.0

    intervals.sort(key=lambda x: x[0])

    merged = []

    current_start, current_end = intervals[0]

    for start, end in intervals[1:]:

        if start <= current_end:
            current_end = max(current_end, end)

        else:
            merged.append((current_start, current_end))
            current_start, current_end = start, end

    merged.append((current_start, current_end))

    return sum(
        end - start
        for start, end in merged
    )


# ============================================================
# 5. ADJACENCY-AWARE CYLINDER GROUPING
# ============================================================

def normalize_adjacency(adjacency_data):
    """
    Convert supported adjacency formats into face-ID pairs.
    """

    pairs = []

    if isinstance(adjacency_data, dict):

        for face_id, neighbours in adjacency_data.items():

            for neighbour in neighbours:
                pairs.append((int(face_id), int(neighbour)))

    elif isinstance(adjacency_data, list):

        for item in adjacency_data:

            if isinstance(item, (list, tuple)) and len(item) == 2:
                pairs.append((int(item[0]), int(item[1])))

            elif isinstance(item, dict):
                face_a = item.get("face_a", item.get("source"))
                face_b = item.get("face_b", item.get("target"))

                if face_a is not None and face_b is not None:
                    pairs.append((int(face_a), int(face_b)))

    return pairs


def group_cylinders(faces, adjacency_pairs):
    """
    Group cylindrical faces only when all conditions hold:

    1. The faces are directly adjacent in the B-Rep graph.
    2. Their radii are approximately equal.
    3. They share the same cylindrical axis.

    Connected compatible faces are grouped together.
    """

    cylinders = {
        int(face["face_id"]): face
        for face in faces
        if (
            face.get("surface_type") == "cylinder"
            and face.get("radius") is not None
            and face.get("axis_origin") is not None
            and face.get("axis_direction") is not None
        )
    }

    parent = {
        face_id: face_id
        for face_id in cylinders
    }

    def find(face_id):

        if parent[face_id] != face_id:
            parent[face_id] = find(parent[face_id])

        return parent[face_id]

    def union(face_a, face_b):

        root_a = find(face_a)
        root_b = find(face_b)

        if root_a != root_b:
            parent[root_b] = root_a

    # Merge only adjacent, coaxial, equal-radius cylinders.
    for id_a, id_b in adjacency_pairs:

        if id_a not in cylinders or id_b not in cylinders:
            continue

        face_a = cylinders[id_a]
        face_b = cylinders[id_b]

        same_radius = (
            abs(face_a["radius"] - face_b["radius"])
            <= RADIUS_TOLERANCE
        )

        if same_radius and same_axis(face_a, face_b):
            union(id_a, id_b)

    grouped_faces = {}

    for face_id, face in cylinders.items():

        root = find(face_id)

        grouped_faces.setdefault(root, []).append(face)

    groups = [
        sorted(
            group,
            key=lambda face: int(face["face_id"])
        )
        for group in grouped_faces.values()
    ]

    return groups


# ============================================================
# 6. CALCULATE GROUP GEOMETRY
# ============================================================

def calculate_group_geometry(
    group,
    recognition_faces
):
    """
    Calculate combined geometry for a cylindrical group.
    """

    representative = group[0]

    radius = sum(
        face["radius"]
        for face in group
    ) / len(group)

    axis = normalize(
        representative["axis_direction"]
    )

    total_area = sum(
        face.get("area", 0.0)
        for face in group
    )

    intervals = []

    for face in group:

        bbox = get_face_bbox(
            face,
            recognition_faces
        )

        interval = projected_bbox_interval(
            bbox,
            axis
        )

        if interval is not None:
            intervals.append(interval)

    axial_extent = merged_interval_length(intervals)

    if axial_extent > 1e-9 and radius > 1e-9:

        theoretical_area = (
            2.0 * math.pi * radius * axial_extent
        )

        coverage = min(
            1.0,
            total_area / theoretical_area
        )

    else:
        coverage = 0.0

    return {
        "radius": radius,
        "diameter": 2.0 * radius,
        "axis_origin": representative["axis_origin"],
        "axis_direction": axis,
        "face_ids": [
            int(face["face_id"])
            for face in group
        ],
        "face_count": len(group),
        "total_area": total_area,
        "axial_extent": axial_extent,
        "cylindrical_coverage": coverage,
    }


# ============================================================
# 7. DRAWING DIMENSION EXTRACTION
# ============================================================

def find_dimension_records(data):
    """
    Recursively find dimension records in the drawing JSON.
    """

    records = []

    if isinstance(data, dict):

        for key, value in data.items():

            if key.lower() in (
                "dimensions",
                "dimension_annotations"
            ) and isinstance(value, list):

                records.extend(
                    item for item in value
                    if isinstance(item, dict)
                )

            else:
                records.extend(
                    find_dimension_records(value)
                )

    elif isinstance(data, list):

        for item in data:
            records.extend(
                find_dimension_records(item)
            )

    return records


def get_dimension_text(record):
    """
    Retrieve a textual dimension representation.
    """

    for key in (
        "text",
        "value",
        "dimension",
        "label",
        "description"
    ):

        value = record.get(key)

        if value is not None:
            return str(value)

    return ""


def extract_diameter(record):
    """
    Extract a diameter from strings such as:
        Ø16
        Ø16 THRU X 3
        DIA 20
        diameter: 32

    Returns None when no diameter is identified.
    """

    text = get_dimension_text(record)

    patterns = [
        r"[Øø⌀]\s*(\d+(?:\.\d+)?)",
        r"\bDIA(?:METER)?\s*[:=]?\s*(\d+(?:\.\d+)?)",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        if match:
            return float(match.group(1))

    return None


def extract_expected_count(record):
    """
    Extract repeated feature count.

    Example:
        Ø16 THRU X 3 -> 3
    """

    text = get_dimension_text(record)

    patterns = [
        r"\bX\s*(\d+)\b",
        r"\b(\d+)\s*(?:HOLES?|PLACES?)\b",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        if match:
            return int(match.group(1))

    count = record.get("expected_count")

    if count is not None:
        return int(count)

    return 1


def get_feature_name(record):
    """
    Get the feature name associated with a dimension.
    """

    for key in (
        "feature",
        "feature_name",
        "name",
        "description"
    ):

        value = record.get(key)

        if value is not None:
            return str(value)

    return "unknown_feature"


# ============================================================
# 8. CORRESPONDENCE SCORING
# ============================================================

def score_candidates(
    target_diameter,
    candidates
):
    """
    Score candidates using:

        0.30 * radius score
        0.50 * coverage score
        0.20 * axial extent score

    Scores are heuristic rankings, not probabilities.
    """

    matching = []

    diameter_tolerance = 2.0 * RADIUS_TOLERANCE

    for candidate in candidates:

        diameter_error = abs(
            candidate["diameter"] - target_diameter
        )

        if diameter_error > diameter_tolerance:
            continue

        radius_score = max(
            0.0,
            1.0 - diameter_error / diameter_tolerance
        )

        matching.append({
            **candidate,
            "radius_score": radius_score,
        })

    if not matching:
        return []

    maximum_extent = max(
        candidate["axial_extent"]
        for candidate in matching
    )

    for candidate in matching:

        if maximum_extent > 1e-9:

            extent_score = (
                candidate["axial_extent"] / maximum_extent
            )

        else:
            extent_score = 0.0

        coverage_score = candidate["cylindrical_coverage"]

        final_score = (
            WEIGHTS["radius"] * candidate["radius_score"]
            + WEIGHTS["coverage"] * coverage_score
            + WEIGHTS["extent"] * extent_score
        )

        candidate["extent_score"] = extent_score
        candidate["coverage_score"] = coverage_score
        candidate["score"] = final_score

    matching.sort(
        key=lambda candidate: candidate["score"],
        reverse=True
    )

    return matching


# ============================================================
# 9. GENERATE CORRESPONDENCES
# ============================================================

def generate_correspondences(
    drawing,
    faces,
    recognition,
    adjacency_pairs
):
    """
    Match drawing diameter dimensions with 3D cylindrical groups.
    """

    recognition_faces = {
        int(face["face_id"]): face
        for face in recognition.get("faces", [])
    }

    groups = group_cylinders(
        faces,
        adjacency_pairs
    )

    candidate_geometry = []

    for group in groups:

        geometry = calculate_group_geometry(
            group,
            recognition_faces
        )

        candidate_geometry.append(geometry)

    dimensions = find_dimension_records(drawing)

    results = []

    for dimension in dimensions:

        target_diameter = extract_diameter(dimension)

        # This version focuses on diameter-to-cylinder matching.
        if target_diameter is None:
            continue

        feature_name = get_feature_name(dimension)

        expected_count = extract_expected_count(dimension)

        candidates = score_candidates(
            target_diameter,
            candidate_geometry
        )

        # Determine correspondence status.
        if not candidates:

            status = "no_candidate"

        elif expected_count > 1:

            if len(candidates) == expected_count:
                status = "candidate_count_matches"
            else:
                status = "count_mismatch"

        else:

            top_score = candidates[0]["score"]

            if len(candidates) > 1:

                margin = (
                    top_score - candidates[1]["score"]
                )

            else:
                margin = top_score

            if top_score >= 0.70 and margin >= 0.15:
                status = "likely_single_match"
            else:
                status = "ambiguous"

        results.append({
            "feature": feature_name,
            "dimension_text": get_dimension_text(dimension),
            "target_diameter": target_diameter,
            "expected_count": expected_count,
            "view": dimension.get("view_id"),
            "status": status,
            "candidates": candidates,
        })

    return results


# ============================================================
# 10. MAIN PIPELINE
# ============================================================

def main():

    print("Loading input files...")

    with open(GEOMETRY_FILE, "r", encoding="utf-8") as f:
        faces = json.load(f)

    with open(RECOGNITION_FILE, "r", encoding="utf-8") as f:
        recognition = json.load(f)

    with open(DRAWING_FILE, "r", encoding="utf-8") as f:
        drawing = json.load(f)

    with open(GRAPH_FILE, "r", encoding="utf-8") as f:
        graph = json.load(f)

    adjacency_data = graph["face_adjacency"]

    adjacency_pairs = normalize_adjacency(
        adjacency_data
    )

    print("Generating cylindrical groups...")

    groups = group_cylinders(
        faces,
        adjacency_pairs
    )

    print(f"Total cylindrical groups: {len(groups)}")

    print("Generating correspondences...")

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
        "total_cylindrical_groups": len(groups),
        "total_dimensions_processed": len(results),
        "correspondences": results,
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)

    print("\nCorrespondence analysis completed.")

    print(f"Output saved to:\n{OUTPUT_FILE}")

    print("\nCorrespondence summary:")

    for result in results:

        print("\nFeature:", result["feature"])
        print("Dimension:", result["dimension_text"])
        print("Status:", result["status"])

        for candidate in result["candidates"]:

            print(
                "  Faces:",
                candidate["face_ids"],
                "| Diameter:",
                round(candidate["diameter"], 3),
                "| Length:",
                round(candidate["axial_extent"], 3),
                "| Coverage:",
                round(candidate["cylindrical_coverage"], 3),
                "| Score:",
                round(candidate["score"], 3)
            )


if __name__ == "__main__":
    main()
