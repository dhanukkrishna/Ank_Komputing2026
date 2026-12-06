
import json
import math
from pathlib import Path
from collections import defaultdict

PROJECT_DIR = Path(r"D:\ank_2026\Project_PMI")
OUTPUT_DIR = PROJECT_DIR / "outputs" / "3d"

print("Project directory:", PROJECT_DIR)
print("Output directory:", OUTPUT_DIR)
print("Directory exists:", OUTPUT_DIR.exists())

CANDIDATES = {
    "main_bore": [1, 39],
    "candidate_24": [24],
    "candidate_32": [32],
    "candidate_34": [34],
}


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


analytic = load_json(OUTPUT_DIR / "analytic_geometry.json")
recognition = load_json(OUTPUT_DIR / "3d_recognition.json")

analytic_faces = {f["face_id"]: f for f in analytic}
recognition_faces = {
    f["face_id"]: f for f in recognition["faces"]
}


def normalize(v):
    length = math.sqrt(sum(x * x for x in v))
    if length == 0:
        raise ValueError("Zero-length direction vector")
    return [x / length for x in v]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def norm(v):
    return math.sqrt(dot(v, v))


def get_bbox(face_id):
    return recognition_faces[face_id]["geometry"]["bounding_box"]


def bbox_corners(b):
    return [
        [x, y, z]
        for x in [b["xmin"], b["xmax"]]
        for y in [b["ymin"], b["ymax"]]
        for z in [b["zmin"], b["zmax"]]
    ]


def projected_interval(face_id, axis):
    corners = bbox_corners(get_bbox(face_id))
    projections = [dot(p, axis) for p in corners]
    return min(projections), max(projections)


def merged_extent(intervals):
    intervals.sort()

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


def line_distance(p1, u1, p2, u2):
    """Shortest distance between two infinite 3D lines."""

    direction_cross = cross(u1, u2)
    cross_length = norm(direction_cross)
    difference = [p2[i] - p1[i] for i in range(3)]

    if cross_length < 1e-8:
        # Parallel lines
        return norm(cross(difference, u1))

    # Non-parallel lines
    return abs(dot(difference, direction_cross)) / cross_length


def compare_axis(reference, candidate):
    u1 = reference["axis_direction"]
    u2 = candidate["axis_direction"]

    # Absolute dot product makes opposite directions equivalent
    cosine = max(-1.0, min(1.0, abs(dot(u1, u2))))
    angle = math.degrees(math.acos(cosine))

    distance = line_distance(
        reference["axis_origin"],
        u1,
        candidate["axis_origin"],
        u2
    )

    return angle, distance


def describe_candidate(name, face_ids):

    records = [analytic_faces[i] for i in face_ids]

    # Use the first face as the reference cylinder axis
    reference_axis = normalize(records[0]["axis_direction"])
    axis_origin = records[0]["axis_origin"]

    radii = [r["radius"] for r in records]
    radius = sum(radii) / len(radii)

    total_area = sum(r["area"] for r in records)

    intervals = [
        projected_interval(face_id, reference_axis)
        for face_id in face_ids
    ]

    axial_extent = merged_extent(intervals)

    theoretical_area = 2 * math.pi * radius * axial_extent

    coverage = (
        total_area / theoretical_area
        if theoretical_area > 0 else 0
    )

    # Check whether all faces in this group have aligned axes
    internal_angles = []

    for record in records[1:]:
        direction = normalize(record["axis_direction"])
        cosine = max(-1.0, min(1.0, abs(dot(reference_axis, direction))))
        internal_angles.append(math.degrees(math.acos(cosine)))

    return {
        "name": name,
        "face_ids": face_ids,
        "radius": radius,
        "total_area": total_area,
        "axial_extent": axial_extent,
        "coverage": coverage,
        "axis_origin": axis_origin,
        "axis_direction": reference_axis,
        "internal_axis_angles": internal_angles,
    }


# Calculate descriptors
descriptors = {}

for name, face_ids in CANDIDATES.items():
    descriptors[name] = describe_candidate(name, face_ids)

reference = descriptors["main_bore"]

print("\nGEOMETRIC CANDIDATE COMPARISON")
print("=" * 75)

for name, candidate in descriptors.items():

    angle, distance = compare_axis(reference, candidate)

    print(f"\nCandidate: {name}")
    print("Faces:", candidate["face_ids"])
    print(f"Radius: {candidate['radius']:.3f} mm")
    print(f"Area: {candidate['total_area']:.3f} mm2")
    print(f"Axial extent: {candidate['axial_extent']:.3f} mm")
    print(f"Cylindrical coverage: {candidate['coverage']:.3f}")

    print(f"Axis angle vs main bore: {angle:.2f} degrees")
    print(f"Axis line distance: {distance:.3f} mm")

    if candidate["internal_axis_angles"]:
        print(
            "Internal axis mismatch:",
            candidate["internal_axis_angles"]
        )

# Save report
report = []

for name, candidate in descriptors.items():

    angle, distance = compare_axis(reference, candidate)

    item = dict(candidate)
    item["axis_angle_vs_main_bore"] = angle
    item["axis_line_distance_vs_main_bore"] = distance

    report.append(item)

unified_dir = PROJECT_DIR / "outputs" / "unified"
unified_dir.mkdir(parents=True, exist_ok=True)

report_path = unified_dir / "geometry_candidate_report.json"

with open(report_path, "w") as f:
    json.dump(report, f, indent=4)

print("\nSaved report:")
print(report_path)

