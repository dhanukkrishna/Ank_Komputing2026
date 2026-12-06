
import json
import math
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]

GEOMETRY_FILE = ROOT / "outputs/3d/analytic_geometry.json"
DRAWING_FILE = ROOT / "outputs/2d/2d_recognition.json"

RADIUS_TOLERANCE = 0.05
AXIS_TOLERANCE = 0.01


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def subtract(a, b):
    return [x - y for x, y in zip(a, b)]


def cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    ]


def norm(v):
    return math.sqrt(dot(v, v))


def normalize(v):
    length = norm(v)
    return [x / length for x in v]


def same_axis(face_a, face_b):
    """
    Check whether two cylinders lie on the same infinite axis line.
    Direction signs may be opposite.
    """
    da = normalize(face_a["axis_direction"])
    db = normalize(face_b["axis_direction"])

    # Parallel or anti-parallel directions
    if abs(dot(da, db)) < 1.0 - AXIS_TOLERANCE:
        return False

    origin_delta = subtract(
        face_a["axis_origin"],
        face_b["axis_origin"]
    )

    # Perpendicular distance between parallel axis lines
    distance = norm(cross(origin_delta, da))

    return distance < AXIS_TOLERANCE


def group_cylinders(faces):
    cylinders = [
        f for f in faces
        if f.get("surface_type") == "cylinder"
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

        # Handles Ø and the common corrupted encoding Ã˜
        cleaned = value.replace("Ã˜", "Ø").replace("∅", "Ø")

        import re
        match = re.search(r"(\d+(?:\.\d+)?)", cleaned)

        if not match:
            continue

        diameter = float(match.group(1))

        feature_name = dimension.get("feature", "unknown")

        count_match = re.search(
            r"[xX×]\s*(\d+)",
            cleaned
        )

        expected_count = (
            int(count_match.group(1))
            if count_match else 1
        )

        targets.append({
            "drawing_value": cleaned,
            "diameter": diameter,
            "radius": diameter / 2,
            "feature": feature_name,
            "expected_count": expected_count,
            "view_id": dimension.get("view_id")
        })

    return targets


def generate_correspondences(drawing, faces):
    groups = group_cylinders(faces)
    targets = extract_diameter_targets(drawing)

    results = []

    for target in targets:

        candidates = []

        for group in groups:
            radius = group[0]["radius"]
            radius_error = abs(radius - target["radius"])

            if radius_error > RADIUS_TOLERANCE:
                continue

            face_ids = [
                face["face_id"] for face in group
            ]

            candidates.append({
                "face_ids": face_ids,
                "radius": radius,
                "diameter": 2 * radius,
                "axis_origin": group[0]["axis_origin"],
                "axis_direction": group[0]["axis_direction"],
                "face_count": len(group),
                "radius_error": radius_error,
                "score": max(
                    0.0,
                    1.0 - radius_error / RADIUS_TOLERANCE
                )
            })

        results.append({
            "drawing_feature": target["feature"],
            "drawing_dimension": target["drawing_value"],
            "expected_diameter": target["diameter"],
            "expected_count": target["expected_count"],
            "candidate_groups": candidates,
            "status": (
                "candidate_found" if candidates
                else "unmatched"
            )
        })

    return results


def main():
    with open(GEOMETRY_FILE, "r") as f:
        faces = json.load(f)

    with open(DRAWING_FILE, "r", encoding="utf-8") as f:
        drawing_data = json.load(f)

    drawing = (
        drawing_data[0]
        if isinstance(drawing_data, list)
        else drawing_data
    )

    results = generate_correspondences(drawing, faces)

    output = {
        "method": "cylindrical_radius_and_axis_grouping",
        "total_cylindrical_groups": len(
            group_cylinders(faces)
        ),
        "correspondences": results
    }

    output_dir = ROOT / "outputs/unified"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "correspondence_candidates.json"

    with open(output_file, "w") as f:
        json.dump(output, f, indent=4)

    print("\nCORRESPONDENCE CANDIDATES")


    for item in results:
        print(
            f"\nDrawing feature: {item['drawing_feature']}"
        )
        print(
            f"Dimension: {item['drawing_dimension']}"
        )
        print(
            f"Expected number of features: "
            f"{item['expected_count']}"
        )

        for candidate in item["candidate_groups"]:
            print(
                f"  Faces: {candidate['face_ids']} | "
                f"Diameter: {candidate['diameter']:.2f} | "
                f"Score: {candidate['score']:.3f}"
            )

        if not item["candidate_groups"]:
            print("  No matching cylindrical group found.")

        print("  Status:", item["status"])

    print("\nSaved:", output_file)


if __name__ == "__main__":
    main()
