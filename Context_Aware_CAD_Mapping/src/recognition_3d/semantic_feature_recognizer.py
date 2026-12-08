
import json
import math
from pathlib import Path


# ============================================================
# VECTOR HELPERS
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


# ============================================================
# CYLINDER GEOMETRY
# ============================================================

def same_cylinder(face_a, face_b, radius_tol=1e-4, axis_tol=1e-4):
    pa = face_a.get("surface_parameters", {})
    pb = face_b.get("surface_parameters", {})

    if not all(k in pa for k in ("radius", "axis_origin", "axis_direction")):
        return False

    if not all(k in pb for k in ("radius", "axis_origin", "axis_direction")):
        return False

    if abs(float(pa["radius"]) - float(pb["radius"])) > radius_tol:
        return False

    axis_a = normalize(get_vector(pa["axis_direction"]))
    axis_b = normalize(get_vector(pb["axis_direction"]))

    # Opposite direction vectors can describe the same axis.
    if abs(dot(axis_a, axis_b)) < 1.0 - axis_tol:
        return False

    origin_a = get_vector(pa["axis_origin"])
    origin_b = get_vector(pb["axis_origin"])

    axis_distance = magnitude(
        cross(subtract(origin_b, origin_a), axis_a)
    )

    return axis_distance < axis_tol


def group_cylindrical_faces(faces):
    cylinder_faces = {
        face["face_id"]: face
        for face in faces
        if face.get("surface_type") == "cylinder"
    }

    visited = set()
    groups = []

    for start_id in cylinder_faces:
        if start_id in visited:
            continue

        stack = [start_id]
        visited.add(start_id)
        group = []

        while stack:
            current_id = stack.pop()
            current_face = cylinder_faces[current_id]
            group.append(current_face)

            for neighbor_id in current_face.get("adjacent_faces", []):
                if neighbor_id not in cylinder_faces:
                    continue

                if neighbor_id in visited:
                    continue

                neighbor = cylinder_faces[neighbor_id]

                if same_cylinder(current_face, neighbor):
                    visited.add(neighbor_id)
                    stack.append(neighbor_id)

        groups.append(group)

    return groups


# ============================================================
# CYLINDER PARAMETER ANALYSIS
# ============================================================

def get_angular_coverage(group):
    """
    Estimate total angular coverage from the U parameter ranges.

    For cylindrical surfaces, U is the angular parameter in radians.
    This is a geometric estimate, not a complete surface validation.
    """
    total = 0.0

    for face in group:
        bounds = face.get("surface_bounds", {})

        if "u_min" not in bounds or "u_max" not in bounds:
            continue

        total += abs(
            float(bounds["u_max"]) - float(bounds["u_min"])
        )

    return total


def get_planar_neighbors(group, face_lookup):
    group_ids = {
        face["face_id"]
        for face in group
    }

    neighbor_ids = set()

    for face in group:
        neighbor_ids.update(face.get("adjacent_faces", []))

    neighbor_ids.difference_update(group_ids)

    planar_neighbors = []

    for neighbor_id in sorted(neighbor_ids):
        neighbor = face_lookup.get(neighbor_id)

        if neighbor and neighbor.get("surface_type") == "plane":
            planar_neighbors.append(neighbor)

    return sorted(neighbor_ids), planar_neighbors


def get_axial_planar_neighbors(group, planar_neighbors):
    first_parameters = group[0].get("surface_parameters", {})
    axis_data = first_parameters.get("axis_direction")

    if not axis_data:
        return []

    axis = normalize(get_vector(axis_data))
    axial_neighbors = []

    for face in planar_neighbors:
        normal_data = (
            face.get("surface_parameters", {}).get("normal")
        )

        if not normal_data:
            continue

        normal = normalize(get_vector(normal_data))

        if abs(dot(axis, normal)) >= 0.98:
            axial_neighbors.append(face["face_id"])

    return sorted(axial_neighbors)


# ============================================================
# SEMANTIC CLASSIFICATION RULES
# ============================================================

def classify_cylindrical_group(group, face_lookup):
    face_ids = sorted(face["face_id"] for face in group)

    parameters = group[0]["surface_parameters"]
    radius = float(parameters["radius"])
    diameter = 2.0 * radius

    angular_coverage = get_angular_coverage(group)

    neighbor_ids, planar_neighbors = get_planar_neighbors(
        group,
        face_lookup
    )

    axial_neighbors = get_axial_planar_neighbors(
        group,
        planar_neighbors
    )

    orientations = [
        face.get("orientation", "unknown")
        for face in group
    ]

    reversed_count = orientations.count("reversed")

    full_circular_coverage = angular_coverage >= (
        2.0 * math.pi - 0.15
    )

    half_circular_coverage = (
        math.pi - 0.15
        <= angular_coverage
        <= math.pi + 0.15
    )

    evidence = [
        f"Source cylindrical faces: {face_ids}",
        f"Radius: {radius:.4f} STEP native units",
        f"Diameter: {diameter:.4f} STEP native units",
        f"Angular coverage: {math.degrees(angular_coverage):.2f} degrees",
        f"Adjacent planar faces: {[f['face_id'] for f in planar_neighbors]}",
        f"Axial planar neighbors: {axial_neighbors}",
        f"Face orientations: {orientations}",
    ]

    feature_type = "cylindrical_surface_candidate"
    rule_score = 0.0
    reasons = []

    # --------------------------------------------------------
    # RULE 1: THROUGH-HOLE CANDIDATE
    # --------------------------------------------------------

    if (
        full_circular_coverage
        and len(axial_neighbors) >= 2
        and reversed_count >= 1
    ):
        feature_type = "through_hole_candidate"
        rule_score = 0.90

        reasons.extend([
            "Combined cylindrical patches cover approximately 360 degrees.",
            "At least two axial planar boundaries were detected.",
            "At least one cylindrical face has reversed orientation.",
        ])

    # --------------------------------------------------------
    # RULE 2: ROUNDED LUG-END CANDIDATE
    # --------------------------------------------------------

    elif (
        half_circular_coverage
        and len(planar_neighbors) >= 3
        and len(axial_neighbors) >= 2
    ):
        feature_type = "rounded_lug_end_candidate"
        rule_score = 0.82

        reasons.extend([
            "Cylindrical surface covers approximately 180 degrees.",
            "The surface is connected to multiple planar faces.",
            "Two axial planar boundaries were detected.",
            "This geometry is consistent with a rounded external lug end.",
        ])

    # --------------------------------------------------------
    # RULE 3: UNRESOLVED CYLINDRICAL FEATURE
    # --------------------------------------------------------

    else:
        reasons.append(
            "Current geometric rules do not establish a more specific "
            "manufacturing feature."
        )

    return {
        "feature_type": feature_type,
        "source_face_ids": face_ids,
        "parameters": {
            "radius": radius,
            "diameter": diameter,
            "axis_origin": parameters.get("axis_origin"),
            "axis_direction": parameters.get("axis_direction"),
            "angular_coverage_degrees": round(
                math.degrees(angular_coverage), 3
            ),
        },
        "topology": {
            "adjacent_face_ids": sorted(neighbor_ids),
            "adjacent_planar_face_ids": [
                face["face_id"] for face in planar_neighbors
            ],
            "axial_planar_neighbor_ids": axial_neighbors,
        },
        "evidence": evidence,
        "classification_reasons": reasons,
        "rule_match_score": round(rule_score, 3),
        "recognition_status": "candidate_requires_validation",
    }


# ============================================================
# MAIN SEMANTIC RECOGNITION FUNCTION
# ============================================================

def recognize_semantic_features(geometry_data, output_path=None):
    faces = geometry_data.get("faces", [])

    if not faces:
        raise ValueError(
            "No faces found. Run STEP geometric extraction first."
        )

    face_lookup = {
        face["face_id"]: face
        for face in faces
    }

    cylinder_groups = group_cylindrical_faces(faces)

    features = []

    for index, group in enumerate(cylinder_groups, start=1):
        feature = classify_cylindrical_group(
            group,
            face_lookup
        )

        feature["feature_id"] = f"MF_{index:03d}"
        features.append(feature)

    feature_counts = {}

    for feature in features:
        name = feature["feature_type"]
        feature_counts[name] = feature_counts.get(name, 0) + 1

    output_data = {
        "source_geometry": geometry_data.get(
            "model_metadata", {}
        ),
        "recognition_method": "rule_based_semantic_geometry_topology",
        "summary": {
            "total_faces": len(faces),
            "cylindrical_face_groups": len(cylinder_groups),
            "semantic_feature_candidate_count": len(features),
            "feature_type_counts": feature_counts,
        },
        "features": features,
        "recognition_notes": [
            "Surface types are geometric evidence, not final manufacturing labels.",
            "A through_hole_candidate requires further solid/topology validation.",
            "A rounded_lug_end_candidate is not automatically a fillet.",
            "Slots, pockets, bosses, and chamfers are not yet classified by this version.",
            "Rule match scores are heuristic and are not calibrated probabilities.",
            "Dimensions use STEP native units; verify units before comparing with drawing dimensions.",
        ],
    }

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(
                output_data,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

        print(
            f"Semantic feature results saved to: {output_path}"
        )

    return output_data
