
"""
Context Reasoner
----------------
Evaluates candidate 2D-3D correspondences using:

1. Feature type compatibility
2. B-Rep topology and face adjacency
3. Spatial symmetry and grouping
4. Relationships between drawing annotations
5. Semantic evidence from drawing descriptions

Important:
- This module does not confirm final correspondence.
- All scores are heuristic, not probabilities.
- STEP units are not assumed to be millimeters.
- Multiple candidates are preserved when ambiguity remains.
"""

import json
import re
from pathlib import Path
from itertools import combinations


# ============================================================
# CONFIGURATION
# ============================================================

WEIGHTS = {
    "type": 0.25,
    "topology": 0.25,
    "symmetry": 0.20,
    "cross_feature": 0.20,
    "semantic": 0.10
}

SUPPORTED_THRESHOLD = 0.72
AMBIGUOUS_THRESHOLD = 0.45


# ============================================================
# JSON UTILITIES
# ============================================================

def load_json(path):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


# ============================================================
# GENERAL UTILITIES
# ============================================================

def safe_float(value):

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def vector_distance(a, b):

    if not a or not b:
        return None

    dx = a["x"] - b["x"]
    dy = a["y"] - b["y"]
    dz = a["z"] - b["z"]

    return (dx ** 2 + dy ** 2 + dz ** 2) ** 0.5


def get_face_ids(feature):

    return [
        int(face_id)
        for face_id in feature.get("source_face_ids", [])
    ]


# ============================================================
# GEOMETRY INDEX
# ============================================================

def build_face_index(geometry_data):

    return {
        int(face["face_id"]): face
        for face in geometry_data.get("faces", [])
    }


def get_model_center(face_index):

    centroids = [
        face.get("centroid")
        for face in face_index.values()
        if face.get("centroid")
    ]

    if not centroids:
        return {"x": 0, "y": 0, "z": 0}

    return {
        axis: (
            min(c[axis] for c in centroids)
            + max(c[axis] for c in centroids)
        ) / 2
        for axis in ("x", "y", "z")
    }


def get_model_diagonal(face_index):

    centroids = [
        face.get("centroid")
        for face in face_index.values()
        if face.get("centroid")
    ]

    if not centroids:
        return 1.0

    ranges = [
        max(c[axis] for c in centroids)
        - min(c[axis] for c in centroids)
        for axis in ("x", "y", "z")
    ]

    diagonal = sum(value ** 2 for value in ranges) ** 0.5

    return max(diagonal, 1e-9)


# ============================================================
# FEATURE INDEX
# ============================================================

def build_feature_index(normalized_data):

    return {
        feature["feature_id"]: feature
        for feature in normalized_data[
            "model_3d"
        ]["features"]
    }


def build_drawing_feature_index(normalized_data):

    return {
        feature["feature_id"]: feature
        for feature in normalized_data[
            "drawing_2d"
        ]["features"]
    }


# ============================================================
# FEATURE CENTROIDS
# ============================================================

def get_feature_center(feature, face_index):

    parameters = feature.get("parameters", {})

    # Semantic cylindrical features already have axis origins.
    axis_origin = parameters.get("axis_origin")

    if axis_origin:
        return axis_origin

    # Slot candidates do not necessarily have an axis origin.
    # Estimate their center from their source faces.
    face_ids = get_face_ids(feature)

    centroids = []

    for face_id in face_ids:

        face = face_index.get(face_id)

        if face and face.get("centroid"):
            centroids.append(face["centroid"])

    if not centroids:
        return None

    return {
        axis: sum(c[axis] for c in centroids) / len(centroids)
        for axis in ("x", "y", "z")
    }


# ============================================================
# TOPOLOGICAL REASONING
# ============================================================

def evaluate_topology(feature, face_index):

    face_ids = get_face_ids(feature)

    valid_faces = [
        face_index[face_id]
        for face_id in face_ids
        if face_id in face_index
    ]

    if not valid_faces:

        return {
            "score": 0.0,
            "valid": False,
            "reasons": ["No source faces found in geometry."]
        }

    feature_type = feature.get("feature_type", "")

    reasons = []
    score = 0.0

    if feature_type == "through_hole_candidate":

        cylinder_count = sum(
            face.get("surface_type") == "cylinder"
            for face in valid_faces
        )

        adjacency_sets = [
            set(face.get("adjacent_faces", []))
            for face in valid_faces
        ]

        shared_adjacency = (
            set.intersection(*adjacency_sets)
            if len(adjacency_sets) >= 2
            else set()
        )

        if cylinder_count == len(face_ids) and len(face_ids) >= 2:

            score = 0.70
            reasons.append(
                "Source faces are cylindrical surfaces."
            )

        if shared_adjacency:

            score += 0.30
            reasons.append(
                "Cylindrical source faces share adjacent faces."
            )

    elif feature_type == "rounded_lug_end_candidate":

        cylindrical = all(
            face.get("surface_type") == "cylinder"
            for face in valid_faces
        )

        planar_neighbors = set(
            feature.get("topology", {}).get(
                "adjacent_planar_face_ids", []
            )
        )

        if cylindrical:

            score = 0.60
            reasons.append(
                "Rounded lug candidate is supported by cylindrical geometry."
            )

        if len(planar_neighbors) >= 2:

            score += 0.40
            reasons.append(
                "Rounded surface connects to multiple planar faces."
            )

    elif feature_type == "slot_or_groove_candidate":

        planar_count = sum(
            face.get("surface_type") == "plane"
            for face in valid_faces
        )

        common_faces = set(
            feature.get("topology", {}).get(
                "common_connecting_face_ids", []
            )
        )

        if planar_count == len(face_ids) and len(face_ids) >= 2:

            score = 0.60
            reasons.append(
                "Candidate source faces are planar."
            )

        if common_faces:

            score += 0.40
            reasons.append(
                "Source faces have common connecting faces."
            )

    else:

        score = 0.50
        reasons.append(
            "No specialized topology evaluator for this feature type."
        )

    score = min(score, 1.0)

    return {
        "score": round(score, 4),
        "valid": True,
        "source_face_count": len(face_ids),
        "reasons": reasons
    }


# ============================================================
# SPATIAL GROUPING AND SYMMETRY
# ============================================================

def evaluate_spatial_groups(
    features,
    face_index,
    model_center,
    model_diagonal
):

    groups = {}

    for feature in features:

        feature_type = feature.get("feature_type")

        if feature_type not in (
            "through_hole_candidate",
            "rounded_lug_end_candidate"
        ):
            continue

        groups.setdefault(feature_type, []).append(feature)

    results = {}

    for feature_type, group in groups.items():

        if len(group) < 2:
            continue

        pair_results = []

        for feature_a, feature_b in combinations(group, 2):

            center_a = get_feature_center(
                feature_a, face_index
            )

            center_b = get_feature_center(
                feature_b, face_index
            )

            if not center_a or not center_b:
                continue

            # Check whether the two candidates are mirrored
            # around the model's central X/Y plane.
            xy_error = (
                (
                    center_a["x"] - center_b["x"]
                ) ** 2
                +
                (
                    center_a["y"] - center_b["y"]
                ) ** 2
            ) ** 0.5

            z_error = abs(
                center_a["z"] + center_b["z"]
                - 2 * model_center["z"]
            )

            normalized_error = (
                xy_error + z_error
            ) / model_diagonal

            score = max(
                0.0,
                1.0 - normalized_error / 0.05
            )

            pair_results.append({

                "feature_a": feature_a["feature_id"],
                "feature_b": feature_b["feature_id"],

                "score": round(score, 4),

                "xy_error": round(xy_error, 4),
                "z_symmetry_error": round(z_error, 4),

                "interpretation": (
                    "approximately_mirrored"
                    if score >= 0.75
                    else "spatial_symmetry_not_strong"
                )
            })

        results[feature_type] = pair_results

    return results


def get_symmetry_score(feature_id, spatial_groups):

    for pairs in spatial_groups.values():

        for pair in pairs:

            if feature_id in (
                pair["feature_a"],
                pair["feature_b"]
            ):

                return pair["score"]

    return None


# ============================================================
# CROSS-FEATURE RELATIONSHIPS
# ============================================================

def get_planar_neighbors(feature):

    return set(
        feature.get("topology", {}).get(
            "adjacent_planar_face_ids", []
        )
    )


def evaluate_cross_feature_relationships(
    feature,
    all_cad_features
):

    feature_type = feature.get("feature_type")

    related_type = None

    if feature_type == "through_hole_candidate":

        related_type = "rounded_lug_end_candidate"

    elif feature_type == "rounded_lug_end_candidate":

        related_type = "through_hole_candidate"

    else:

        return {
            "score": None,
            "related_features": [],
            "reasons": []
        }

    source_neighbors = get_planar_neighbors(feature)

    if not source_neighbors:

        return {
            "score": None,
            "related_features": [],
            "reasons": []
        }

    relationships = []

    for other in all_cad_features:

        if other["feature_id"] == feature["feature_id"]:
            continue

        if other.get("feature_type") != related_type:
            continue

        other_neighbors = get_planar_neighbors(other)

        shared = source_neighbors.intersection(
            other_neighbors
        )

        if not shared:
            continue

        overlap_score = len(shared) / max(
            1,
            min(
                len(source_neighbors),
                len(other_neighbors)
            )
        )

        relationships.append({

            "related_feature_id": other["feature_id"],

            "shared_planar_face_ids": sorted(shared),

            "overlap_score": round(overlap_score, 4)
        })

    best_score = max(
        (
            item["overlap_score"]
            for item in relationships
        ),
        default=None
    )

    return {
        "score": best_score,
        "related_features": relationships,
        "reasons": (
            ["Candidate shares planar neighbors with the related feature family."]
            if relationships
            else []
        )
    }


# ============================================================
# SEMANTIC REASONING
# ============================================================

def evaluate_semantics(drawing_feature, cad_feature):

    description = (
        drawing_feature.get("description") or ""
    ).lower()

    drawing_type = drawing_feature.get(
        "feature_type", ""
    ).lower()

    cad_type = cad_feature.get(
        "feature_type", ""
    ).lower()

    if not description:

        return {
            "score": None,
            "reason": "No usable drawing description."
        }

    if drawing_type == "hole":

        supported = any(
            word in description
            for word in ("hole", "through", "diameter")
        )

        score = 1.0 if (
            supported and cad_type == "through_hole_candidate"
        ) else 0.0

    elif drawing_type == "cylinder":

        supported = any(
            word in description
            for word in ("lug", "boss", "rounded", "cylindrical")
        )

        score = 1.0 if (
            supported and cad_type == "rounded_lug_end_candidate"
        ) else 0.0

    elif drawing_type == "fillet":

        supported = any(
            word in description
            for word in ("rounded", "radius", "fillet")
        )

        score = 0.65 if (
            supported and cad_type == "rounded_lug_end_candidate"
        ) else 0.0

    elif drawing_type == "slot":

        supported = any(
            word in description
            for word in ("slot", "notch", "groove")
        )

        score = 1.0 if (
            supported and cad_type == "slot_or_groove_candidate"
        ) else 0.0

    elif drawing_type == "boss":

        supported = any(
            word in description
            for word in ("boss", "lug")
        )

        score = 0.5 if supported else 0.0

    elif drawing_type == "chamfer":

        supported = any(
            word in description
            for word in ("chamfer", "bevel")
        )

        score = 1.0 if (
            supported and "chamfer" in cad_type
        ) else 0.0

    else:

        score = None

    return {
        "score": score,
        "reason": (
            "Description supports the candidate feature type."
            if score is not None and score > 0
            else "Description provides insufficient matching evidence."
        )
    }


# ============================================================
# QUANTITY REASONING
# ============================================================

def expected_quantity(description):

    if not description:
        return None

    text = description.lower()

    if re.search(r"\b(two|2)\b", text):
        return 2

    if re.search(r"\b(three|3)\b", text):
        return 3

    if re.search(r"\b(four|4)\b", text):
        return 4

    return None


def evaluate_quantity(drawing_feature, candidate_count):

    expected = expected_quantity(
        drawing_feature.get("description")
    )

    if expected is None:

        return {
            "score": None,
            "expected_quantity": None,
            "candidate_count": candidate_count,
            "reason": "No explicit quantity in drawing description."
        }

    error = abs(expected - candidate_count)

    score = max(
        0.0,
        1.0 - error / max(expected, 1)
    )

    return {
        "score": round(score, 4),
        "expected_quantity": expected,
        "candidate_count": candidate_count,
        "reason": (
            "Candidate quantity agrees with drawing description."
            if error == 0
            else "Candidate quantity differs from drawing description."
        )
    }


# ============================================================
# FINAL HEURISTIC SCORE
# ============================================================

def calculate_context_score(components):

    available = {
        key: value
        for key, value in components.items()
        if value is not None
    }

    if not available:
        return 0.0

    total_weight = sum(
        WEIGHTS[key]
        for key in available
    )

    score = sum(
        WEIGHTS[key] * value
        for key, value in available.items()
    ) / total_weight

    return round(score, 4)


def classify_candidate(score, components):

    independent_context = sum(
        components.get(key) is not None
        for key in (
            "topology",
            "symmetry",
            "cross_feature"
        )
    )

    # Require more than one independent geometric/context signal
    # before calling a candidate context-supported.
    if (
        score >= SUPPORTED_THRESHOLD
        and independent_context >= 2
    ):

        return "supported_candidate"

    if score >= AMBIGUOUS_THRESHOLD:

        return "ambiguous_candidate"

    return "weak_candidate"


# ============================================================
# MAIN CONTEXT REASONING
# ============================================================

def run_context_reasoning(
    normalized_data,
    candidate_data,
    geometry_data
):

    cad_features = normalized_data[
        "model_3d"
    ]["features"]

    drawing_features = normalized_data[
        "drawing_2d"
    ]["features"]

    face_index = build_face_index(geometry_data)

    cad_index = build_feature_index(normalized_data)

    drawing_index = build_drawing_feature_index(
        normalized_data
    )

    model_center = get_model_center(face_index)

    model_diagonal = get_model_diagonal(face_index)

    # Spatial grouping is calculated once for the CAD model.
    spatial_groups = evaluate_spatial_groups(
        cad_features,
        face_index,
        model_center,
        model_diagonal
    )

    # Count candidates for each drawing feature.
    candidates_by_drawing = {}

    for candidate in candidate_data.get(
        "candidate_pairs", []
    ):

        drawing_id = candidate["drawing_feature_id"]

        candidates_by_drawing.setdefault(
            drawing_id, []
        ).append(candidate)

    results = []
    all_evaluated_candidates = []

    for drawing_feature in drawing_features:

        drawing_id = drawing_feature["feature_id"]

        candidates = candidates_by_drawing.get(
            drawing_id, []
        )

        quantity_result = evaluate_quantity(
            drawing_feature,
            len(candidates)
        )

        evaluated = []

        for candidate in candidates:

            cad_id = candidate["cad_feature_id"]

            cad_feature = cad_index.get(cad_id)

            if cad_feature is None:
                continue

            topology = evaluate_topology(
                cad_feature,
                face_index
            )

            symmetry_score = get_symmetry_score(
                cad_id,
                spatial_groups
            )

            cross_feature = (
                evaluate_cross_feature_relationships(
                    cad_feature,
                    cad_features
                )
            )

            semantic = evaluate_semantics(
                drawing_feature,
                cad_feature
            )

            type_score = candidate.get(
                "scores", {}
            ).get("type_compatibility")

            components = {
                "type": safe_float(type_score),
                "topology": topology["score"],
                "symmetry": symmetry_score,
                "cross_feature": cross_feature["score"],
                "semantic": semantic["score"]
            }

            context_score = calculate_context_score(
                components
            )

            status = classify_candidate(
                context_score,
                components
            )

            item = {

                "drawing_feature_id": drawing_id,

                "cad_feature_id": cad_id,

                "drawing_feature_type": drawing_feature[
                    "feature_type"
                ],

                "cad_feature_type": cad_feature[
                    "feature_type"
                ],

                "source_face_ids": cad_feature.get(
                    "source_face_ids", []
                ),

                "context_scores": {
                    **components,
                    "overall_context_score": context_score,
                    "score_type": "heuristic_not_probability"
                },

                "evidence": {

                    "topology": topology,

                    "spatial_symmetry_score": symmetry_score,

                    "cross_feature_relationships": cross_feature,

                    "semantic": semantic,

                    "quantity": quantity_result
                },

                "mapping_status": status
            }

            evaluated.append(item)
            all_evaluated_candidates.append(item)

        evaluated.sort(
            key=lambda item: item[
                "context_scores"
            ]["overall_context_score"],
            reverse=True
        )

        if not evaluated:

            mapping_status = "unmatched"

        elif any(
            item["mapping_status"] == "supported_candidate"
            for item in evaluated
        ):

            mapping_status = "context_supported_candidates"

        else:

            mapping_status = "ambiguous_candidates"

        results.append({

            "drawing_feature_id": drawing_id,

            "drawing_feature_type": drawing_feature[
                "feature_type"
            ],

            "description": drawing_feature.get(
                "description"
            ),

            "candidate_count": len(evaluated),

            "quantity_analysis": quantity_result,

            "mapping_status": mapping_status,

            "candidates": evaluated
        })

    return {

        "total_2d_features": len(drawing_features),

        "total_3d_features": len(cad_features),

        "total_candidate_pairs_evaluated": len(
            all_evaluated_candidates
        ),

        "model_center": model_center,

        "spatial_groups": spatial_groups,

        "features": results,

        "candidate_pairs": all_evaluated_candidates,

        "method_notes": [
            "Scores are heuristic rankings, not calibrated probabilities.",
            "STEP dimensions are not compared because units remain unverified.",
            "Candidate relationships do not constitute confirmed correspondence.",
            "Multiple candidates are preserved when evidence is insufficient."
        ]
    }


# ============================================================
# EXECUTION
# ============================================================

def main():

    project_root = Path(__file__).resolve().parents[2]

    normalized_path = (
        project_root
        / "outputs"
        / "mapping"
        / "normalized_features.json"
    )

    candidate_path = (
        project_root
        / "outputs"
        / "mapping"
        / "candidate_correspondences.json"
    )

    geometry_path = (
        project_root
        / "outputs"
        / "3d"
        / "3d_geometry.json"
    )

    output_path = (
        project_root
        / "outputs"
        / "mapping"
        / "context_reasoning.json"
    )

    print("\n2D-3D CONTEXT REASONING")

    print("[1/4] Loading project data...")

    normalized_data = load_json(normalized_path)

    candidate_data = load_json(candidate_path)

    geometry_data = load_json(geometry_path)

    print("[2/4] Evaluating spatial and topological context...")

    results = run_context_reasoning(
        normalized_data,
        candidate_data,
        geometry_data
    )

    print("[3/4] Saving context reasoning results...")

    output = {
        "project": "Context_Aware_CAD_Mapping",
        "module": "context_reasoner",
        "status": "completed",
        "method": "geometry_topology_and_semantic_context",
        **results
    }

    save_json(output, output_path)

    print("[4/4] Context analysis completed.")

    print("\nCONTEXT REASONING SUMMARY")

    print(
        "2D features:",
        results["total_2d_features"]
    )

    print(
        "3D features:",
        results["total_3d_features"]
    )

    print(
        "Candidate pairs:",
        results["total_candidate_pairs_evaluated"]
    )

    print("\nFEATURE RESULTS")

    for feature in results["features"]:

        print(
            f"{feature['drawing_feature_id']} | "
            f"{feature['drawing_feature_type']} | "
            f"Candidates: {feature['candidate_count']} | "
            f"Status: {feature['mapping_status']}"
        )

        for candidate in feature["candidates"]:

            print(
                f"    -> {candidate['cad_feature_id']} | "
                f"Score: "
                f"{candidate['context_scores']['overall_context_score']:.3f} | "
                f"{candidate['mapping_status']}"
            )

    print("\nSPATIAL GROUP ANALYSIS")

    for feature_type, pairs in results[
        "spatial_groups"
    ].items():

        for pair in pairs:

            print(
                f"{feature_type}: "
                f"{pair['feature_a']} <-> "
                f"{pair['feature_b']} | "
                f"Symmetry: {pair['score']:.3f}"
            )

    print("\nSaved output:")
    print(output_path)


if __name__ == "__main__":
    main()
