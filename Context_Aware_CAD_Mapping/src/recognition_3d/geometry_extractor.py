
import json
import math
from pathlib import Path


# ---------------------------------------------------------
# GEOMETRIC HELPERS
# ---------------------------------------------------------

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


def magnitude(v):
    return math.sqrt(dot(v, v))


def normalize(v):
    length = magnitude(v)
    if length < 1e-12:
        return [0.0, 0.0, 0.0]
    return [x / length for x in v]


def get_vector(data):
    return [
        float(data["x"]),
        float(data["y"]),
        float(data["z"]),
    ]


def same_cylinder(face_a, face_b, radius_tol=1e-4, axis_tol=1e-4):
    """Check whether two cylindrical faces lie on the same cylinder."""

    pa = face_a["surface_parameters"]
    pb = face_b["surface_parameters"]

    ra = float(pa["radius"])
    rb = float(pb["radius"])

    if abs(ra - rb) > radius_tol:
        return False

    axis_a = normalize(get_vector(pa["axis_direction"]))
    axis_b = normalize(get_vector(pb["axis_direction"]))

    # Opposite axis directions can describe the same geometric axis.
    if abs(dot(axis_a, axis_b)) < 1.0 - axis_tol:
        return False

    origin_a = get_vector(pa["axis_origin"])
    origin_b = get_vector(pb["axis_origin"])

    # Distance between the two axis lines.
    axis_distance = magnitude(
        cross(subtract(origin_b, origin_a), axis_a)
    )

    return axis_distance < axis_tol


# ---------------------------------------------------------
# CYLINDRICAL FACE GROUPING
# ---------------------------------------------------------

def group_cylindrical_faces(faces):
    cylinders = {
        face["face_id"]: face
        for face in faces
        if face.get("surface_type") == "cylinder"
    }

    visited = set()
    groups = []

    for start_id in cylinders:
        if start_id in visited:
            continue

        stack = [start_id]
        visited.add(start_id)
        group = []

        while stack:
            current_id = stack.pop()
            current_face = cylinders[current_id]
            group.append(current_face)

            for neighbor_id in current_face.get("adjacent_faces", []):
                if neighbor_id not in cylinders:
                    continue

                if neighbor_id in visited:
                    continue

                neighbor_face = cylinders[neighbor_id]

                if same_cylinder(current_face, neighbor_face):
                    visited.add(neighbor_id)
                    stack.append(neighbor_id)

        groups.append(group)

    return groups


# ---------------------------------------------------------
# FEATURE CANDIDATE ANALYSIS
# ---------------------------------------------------------

def analyze_cylindrical_group(group, face_lookup):
    face_ids = sorted(face["face_id"] for face in group)

    first_parameters = group[0]["surface_parameters"]
    radius = float(first_parameters["radius"])

    neighbor_ids = set()

    for face in group:
        neighbor_ids.update(face.get("adjacent_faces", []))

    neighbor_ids.difference_update(face_ids)

    planar_neighbors = []

    for neighbor_id in sorted(neighbor_ids):
        neighbor = face_lookup.get(neighbor_id)

        if not neighbor:
            continue

        if neighbor.get("surface_type") == "plane":
            planar_neighbors.append(neighbor)

    axis = normalize(
        get_vector(first_parameters["axis_direction"])
    )

    axial_planar_neighbors = []

    for face in planar_neighbors:
        normal_data = face.get("surface_parameters", {}).get("normal")

        if not normal_data:
            continue

        normal = normalize(get_vector(normal_data))

        # A plane normal parallel to the cylinder axis may
        # represent an end boundary of the cylindrical region.
        if abs(dot(axis, normal)) > 0.98:
            axial_planar_neighbors.append(face["face_id"])

    evidence = [
        f"Connected cylindrical face group: {face_ids}",
        f"Radius approximately {radius:.4f} model units",
        f"Adjacent planar faces: {[f['face_id'] for f in planar_neighbors]}",
        f"Axial planar neighbors: {axial_planar_neighbors}",
    ]

    # This is confidence that a cylindrical feature candidate
    # has been detected, NOT confidence that it is a hole.
    confidence = 0.55

    if len(group) > 1:
        confidence += 0.10
        evidence.append("Multiple connected faces describe the same cylinder")

    if len(planar_neighbors) >= 2:
        confidence += 0.10
        evidence.append("Cylinder is connected to multiple planar faces")

    if len(axial_planar_neighbors) >= 2:
        confidence += 0.05
        evidence.append("Planar neighbors occur along the cylinder axis")

    confidence = min(confidence, 0.80)

    return {
        "feature_type": "cylindrical_feature_candidate",
        "geometric_interpretation": "hole_or_boss_unresolved",
        "possible_interpretations": [
            "hole",
            "boss",
            "rounded_external_cylindrical_surface",
        ],
        "source_face_ids": face_ids,
        "parameters": {
            "radius": radius,
            "diameter": 2.0 * radius,
            "axis_origin": first_parameters["axis_origin"],
            "axis_direction": first_parameters["axis_direction"],
        },
        "topology": {
            "adjacent_face_ids": sorted(neighbor_ids),
            "adjacent_planar_face_ids": [
                face["face_id"] for face in planar_neighbors
            ],
            "axial_planar_neighbor_ids": axial_planar_neighbors,
        },
        "evidence": evidence,
        "candidate_confidence": round(confidence, 3),
        "classification_status": "candidate_requires_validation",
    }


# ---------------------------------------------------------
# MAIN FEATURE RECOGNITION FUNCTION
# ---------------------------------------------------------

def recognize_features(geometry_data, output_path=None):
    faces = geometry_data.get("faces", [])

    if not faces:
        raise ValueError("No faces found in 3D geometry data.")

    face_lookup = {
        face["face_id"]: face
        for face in faces
    }

    cylinder_groups = group_cylindrical_faces(faces)

    features = []

    for index, group in enumerate(cylinder_groups, start=1):
        feature = analyze_cylindrical_group(group, face_lookup)
        feature["feature_id"] = f"CYL_{index:03d}"
        features.append(feature)

    output_data = {
        "source_geometry": geometry_data.get("model_metadata", {}),
        "recognition_method": "rule_based_geometry_topology",
        "summary": {
            "total_faces": len(faces),
            "cylindrical_face_count": sum(
                1 for face in faces
                if face.get("surface_type") == "cylinder"
            ),
            "cylindrical_candidate_count": len(features),
        },
        "features": features,
        "recognition_notes": [
            "A cylindrical surface is not automatically a hole.",
            "Hole-versus-boss classification requires additional evidence.",
            "Candidate confidence is not a calibrated probability.",
            "STEP units are inherited from the source geometry and must be verified.",
        ],
    }

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(output_data, file, indent=4, allow_nan=False)

        print(f"Manufacturing feature candidates saved to: {output_path}")

    return output_data
