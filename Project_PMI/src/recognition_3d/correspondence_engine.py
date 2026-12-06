
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

GEOMETRY_FILE = ROOT / "outputs/3d/analytic_geometry.json"
RECOGNITION_FILE = ROOT / "outputs/3d/3d_recognition.json"
DRAWING_FILE = ROOT / "outputs/2d/2d_recognition.json"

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


def group_cylinders(faces):
    cylinders = [
        face for face in faces
        if face.get("surface_type") == "cylinder"
        and "radius" in face
        and "axis_origin" in face
        and "axis_direction" in face
    ]

    groups = []

    for face in cylinders:
        matching_group = None

        for group in groups:
            representative = group[0]

            same_radius = abs(
                face["radius"] - representative["radius"]
            ) <= RADIUS_TOLERANCE

            if same_radius and same_axis(face, representative):
                matching_group = group
                break

        if matching_group is None:
            groups.append([face])
        else:
            matching_group.append(face)

    return groups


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


def generate_correspondences(drawing, faces, recognition):
    groups = group_cylinders(faces)
    targets = extract_diameter_targets(drawing)

    bbox_by_face = {
        item["face_id"]: item.get("geometry", {}).get("bounding_box")
        for item in recognition.get("faces", [])
    }

    group_geometry = [
        calculate_group_geometry(group, bbox_by_face)
        for group in groups
    ]

    results = []

    for target in targets:
        candidates = []

        # First filter by the actual measured radius.
        for geometry in group_geometry:
            radius_error = abs(
                geometry["radius"] - target["radius"]
            )

            if radius_error > RADIUS_TOLERANCE:
                continue

            candidates.append({
                **geometry,
                "radius_error": radius_error,
                "radius_score": max(
                    0.0,
                    1.0 - radius_error / RADIUS_TOLERANCE
                ),
            })

        if not candidates:
            results.append({
                "drawing_feature": target["feature"],
                "drawing_dimension": target["drawing_value"],
                "expected_diameter": target["diameter"],
                "expected_count": target["expected_count"],
                "view_id": target["view_id"],
                "candidate_groups": [],
                "status": "unmatched",
            })
            continue

        max_extent = max(
            candidate["axial_extent"]
            for candidate in candidates
        )

        for candidate in candidates:
            candidate["extent_score"] = (
                candidate["axial_extent"] / max_extent
                if max_extent > 0 else 0.0
            )

            candidate["heuristic_score"] = (
                WEIGHTS["radius"] * candidate["radius_score"]
                + WEIGHTS["coverage"] * candidate["cylindrical_coverage"]
                + WEIGHTS["extent"] * candidate["extent_score"]
            )

        candidates.sort(
            key=lambda item: item["heuristic_score"],
            reverse=True
        )

        # Do not force a match when the ranking is inconclusive.
        top_score = candidates[0]["heuristic_score"]
        second_score = (
            candidates[1]["heuristic_score"]
            if len(candidates) > 1 else 0.0
        )
        margin = top_score - second_score

        if target["expected_count"] > 1:
            if len(candidates) == target["expected_count"]:
                status = "candidate_count_matches"
            else:
                status = "count_mismatch"
        elif top_score >= 0.70 and margin >= 0.15:
            status = "likely_single_match"
        else:
            status = "ambiguous"

        results.append({
            "drawing_feature": target["feature"],
            "drawing_dimension": target["drawing_value"],
            "expected_diameter": target["diameter"],
            "expected_count": target["expected_count"],
            "view_id": target["view_id"],
            "candidate_groups": candidates,
            "top_score_margin": margin,
            "status": status,
        })

    return results


def main():
    with open(GEOMETRY_FILE, "r", encoding="utf-8") as f:
        faces = json.load(f)

    with open(RECOGNITION_FILE, "r", encoding="utf-8") as f:
        recognition = json.load(f)

    with open(DRAWING_FILE, "r", encoding="utf-8") as f:
        drawing_data = json.load(f)

    drawing = drawing_data[0] if isinstance(drawing_data, list) else drawing_data

    results = generate_correspondences(
        drawing,
        faces,
        recognition
    )

    output = {
        "method": "radius_axial_extent_cylindrical_coverage",
        "score_type": "heuristic_not_probability",
        "weights": WEIGHTS,
        "total_cylindrical_groups": len(group_cylinders(faces)),
        "correspondences": results,
    }

    output_dir = ROOT / "outputs/unified"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "correspondence_candidates.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)

    print("\nCORRESPONDENCE CANDIDATES")

    for item in results:
        print(f"\nFeature: {item['drawing_feature']}")
        print(f"Dimension: {item['drawing_dimension']}")
        print(f"View: {item['view_id']}")

        for candidate in item["candidate_groups"]:
            print(
                f"  Faces: {candidate['face_ids']} | "
                f"Diameter: {candidate['diameter']:.2f} | "
                f"Length: {candidate['axial_extent']:.2f} | "
                f"Coverage: {candidate['cylindrical_coverage']:.3f} | "
                f"Score: {candidate['heuristic_score']:.3f}"
            )

        print("  Status:", item["status"])

    print("\nSaved:", output_file)


if __name__ == "__main__":
    main()
