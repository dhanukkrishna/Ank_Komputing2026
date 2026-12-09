
import json
import math
from pathlib import Path


# ============================================================
# VECTOR UTILITIES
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


def vector_from_dict(data):
    return [
        float(data["x"]),
        float(data["y"]),
        float(data["z"]),
    ]


# ============================================================
# PLANAR FACE VALIDATION
# ============================================================

def get_planar_faces(faces):

    planar_faces = {}

    for face in faces:

        if face.get("surface_type") != "plane":
            continue

        parameters = face.get("surface_parameters", {})

        if "normal" not in parameters:
            continue

        if "centroid" not in face:
            continue

        planar_faces[face["face_id"]] = {
            **face,
            "_normal": normalize(
                vector_from_dict(parameters["normal"])
            ),
            "_centroid": vector_from_dict(face["centroid"]),
        }

    return planar_faces


# ============================================================
# PARALLEL PLANE ANALYSIS
# ============================================================

def analyze_parallel_planes(
    face_a,
    face_b,
    parallel_tolerance=0.995
):

    normal_a = face_a["_normal"]
    normal_b = face_b["_normal"]

    parallelism = abs(dot(normal_a, normal_b))

    if parallelism < parallel_tolerance:
        return None

    centroid_difference = subtract(
        face_b["_centroid"],
        face_a["_centroid"]
    )

    separation = abs(
        dot(centroid_difference, normal_a)
    )

    if separation < 1e-6:
        return None

    return {
        "separation": separation,
        "parallelism": parallelism,
        "reference_normal": normal_a,
    }


# ============================================================
# COMMON PERPENDICULAR NEIGHBORS
# ============================================================

def find_connecting_faces(
    face_a,
    face_b,
    planar_faces,
    perpendicular_tolerance=0.15
):

    neighbors_a = set(
        face_a.get("adjacent_faces", [])
    )

    neighbors_b = set(
        face_b.get("adjacent_faces", [])
    )

    common_neighbors = neighbors_a.intersection(
        neighbors_b
    )

    connecting_faces = []

    reference_normal = face_a["_normal"]

    for face_id in sorted(common_neighbors):

        connector = planar_faces.get(face_id)

        if connector is None:
            continue

        connector_normal = connector["_normal"]

        perpendicularity = abs(
            dot(reference_normal, connector_normal)
        )

        if perpendicularity > perpendicular_tolerance:
            continue

        wall_area = min(
            float(face_a.get("area", 0)),
            float(face_b.get("area", 0))
        )

        connector_area = float(
            connector.get("area", 0)
        )

        # Prefer a connecting face smaller than the
        # two candidate wall faces. This is a heuristic,
        # not a universal requirement for every slot.
        if wall_area > 0 and connector_area >= wall_area:
            continue

        connecting_faces.append({
            "face_id": face_id,
            "area": connector_area,
            "normal": connector.get("surface_parameters", {}).get(
                "normal"
            ),
            "perpendicularity": perpendicularity,
        })

    return connecting_faces


# ============================================================
# SLOT CANDIDATE ANALYSIS
# ============================================================

def analyze_slot_candidates(geometry_data):

    faces = geometry_data.get("faces", [])

    if not faces:
        raise ValueError(
            "No faces available in geometry data."
        )

    planar_faces = get_planar_faces(faces)

    face_ids = sorted(planar_faces)

    candidates = []

    for index, face_id_a in enumerate(face_ids):

        face_a = planar_faces[face_id_a]

        for face_id_b in face_ids[index + 1:]:

            face_b = planar_faces[face_id_b]

            plane_result = analyze_parallel_planes(
                face_a,
                face_b
            )

            if plane_result is None:
                continue

            connectors = find_connecting_faces(
                face_a,
                face_b,
                planar_faces
            )

            if not connectors:
                continue

            separation = plane_result["separation"]
            parallelism = plane_result["parallelism"]

            # Ranking score based on geometric evidence.
            # It is NOT a calibrated probability.
            connector_support = min(
                len(connectors) / 2.0,
                1.0
            )

            candidate_score = (
                0.65 * parallelism
                + 0.35 * connector_support
            )

            candidate_id = (
                f"SLOT_CANDIDATE_{face_id_a}_{face_id_b}"
            )

            candidates.append({

                "feature_id": candidate_id,

                "feature_type": "slot_or_groove_candidate",

                "source_face_ids": [
                    face_id_a,
                    face_id_b
                ],

                "parameters": {
                    "estimated_width": separation,
                    "width_unit": geometry_data.get(
                        "model_metadata", {}
                    ).get(
                        "coordinate_units",
                        "STEP native units"
                    ),
                    "reference_normal": {
                        "x": plane_result["reference_normal"][0],
                        "y": plane_result["reference_normal"][1],
                        "z": plane_result["reference_normal"][2],
                    },
                },

                "topology": {
                    "common_connecting_face_ids": [
                        item["face_id"]
                        for item in connectors
                    ],
                },

                "geometric_evidence": {
                    "parallelism": round(parallelism, 5),
                    "connecting_face_count": len(connectors),
                    "connecting_faces": connectors,
                },

                "candidate_score": round(
                    candidate_score, 3
                ),

                "recognition_status": (
                    "candidate_requires_validation"
                ),

                "possible_interpretations": [
                    "slot",
                    "groove",
                    "notch",
                    "channel",
                ],

                "recognition_notes": [
                    "Two approximately parallel planar faces detected.",
                    "A common perpendicular planar neighbor was detected.",
                    "Width is estimated from the separation of the two planes.",
                    "Further boundary and solid analysis is required "
                    "to distinguish a slot from a groove or notch.",
                ],
            })

    candidates.sort(
        key=lambda item: item["candidate_score"],
        reverse=True
    )

    return candidates


# ============================================================
# MAIN FUNCTION
# ============================================================

def recognize_slot_candidates(
    geometry_data,
    output_path=None
):

    candidates = analyze_slot_candidates(
        geometry_data
    )

    output_data = {

        "source_geometry": geometry_data.get(
            "model_metadata", {}
        ),

        "recognition_method": (
            "parallel_planar_faces_and_topology"
        ),

        "summary": {
            "planar_face_count": sum(
                1 for face in geometry_data.get("faces", [])
                if face.get("surface_type") == "plane"
            ),

            "slot_candidate_count": len(candidates),
        },

        "features": candidates,

        "recognition_notes": [
            "Candidates are not confirmed slots.",
            "The recognizer does not assume a fixed slot width.",
            "The recognizer does not assume a fixed global orientation.",
            "STEP native units are preserved.",
            "Candidate scores are heuristic, not calibrated probabilities.",
            "Some slots may not be detected by this initial planar-face method.",
        ],
    }

    if output_path is not None:

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with output_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                output_data,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False
            )

        print(
            f"Slot candidates saved to: {output_path}"
        )

    return output_data
