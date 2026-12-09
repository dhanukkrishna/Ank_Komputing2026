
"""
Candidate Generator
-------------------
Generates possible correspondences between 2D drawing features
and 3D CAD feature candidates.

This module does not confirm correspondence.
It generates and ranks possible matches for later context reasoning.

Dimensional comparison is disabled until units are verified.
"""

import json
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

TYPE_COMPATIBILITY = {
    "hole": {
        "through_hole_candidate": 1.00
    },

    "cylinder": {
        "rounded_lug_end_candidate": 0.80
    },

    "fillet": {
        # A rounded lug end is not necessarily a fillet.
        # Keep this as weak geometric resemblance only.
        "rounded_lug_end_candidate": 0.35
    },

    "slot": {
        "slot_or_groove_candidate": 0.90
    },

    "boss": {
        # No dedicated boss recognizer exists yet.
    },

    "chamfer": {}
}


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
# UNIT VALIDATION
# ============================================================

def are_units_compatible(data):
    """
    Dimensional comparison is allowed only when the normalizer
    explicitly records verified units or an applied conversion.
    """

    unit_info = data.get("unit_compatibility", {})

    if unit_info.get("status") == "verified":
        return True

    if unit_info.get("conversion_applied") is True:
        return True

    return False


# ============================================================
# FEATURE TYPE COMPATIBILITY
# ============================================================

def get_type_compatibility(feature_2d, feature_3d):

    drawing_type = (
        feature_2d.get("feature_type", "unknown").lower()
    )

    cad_type = (
        feature_3d.get("feature_type", "unknown").lower()
    )

    return TYPE_COMPATIBILITY.get(
        drawing_type, {}
    ).get(cad_type, 0.0)


# ============================================================
# DIMENSION COMPARISON
# ============================================================

def get_dimension_similarity(
    feature_2d,
    feature_3d,
    units_verified
):
    """
    Returns a similarity score between 0 and 1.

    No score is returned when:
    - Units are not verified.
    - No associated dimension exists.
    - The CAD candidate has no corresponding parameter.
    """

    if not units_verified:
        return None, "blocked_unverified_units"

    dimension_references = feature_2d.get(
        "parameters", {}
    ).get("dimension_references", [])

    if not dimension_references:
        return None, "no_associated_dimension"

    cad_parameters = feature_3d.get("parameters", {})

    # This module currently supports diameter and radius
    # comparisons. Width can be added for slot annotations.
    for reference in dimension_references:

        dimension = feature_2d.get(
            "_dimension_lookup", {}
        ).get(reference)

        if not dimension:
            continue

        dimension_type = dimension.get("type", "").lower()
        drawing_value = dimension.get("value_numeric")

        if drawing_value is None:
            continue

        if dimension_type == "diameter":
            cad_value = cad_parameters.get("diameter")

        elif dimension_type == "radius":
            cad_value = cad_parameters.get("radius")

        elif dimension_type == "linear":
            cad_value = cad_parameters.get("estimated_width")

        else:
            continue

        if cad_value is None:
            continue

        cad_value = float(cad_value)
        drawing_value = float(drawing_value)

        if drawing_value == 0:
            continue

        relative_error = abs(
            cad_value - drawing_value
        ) / abs(drawing_value)

        # A configurable tolerance. This is a matching
        # heuristic, not a manufacturing tolerance.
        tolerance = 0.05

        similarity = max(
            0.0,
            1.0 - relative_error / tolerance
        )

        return similarity, "dimension_compared"

    return None, "no_comparable_cad_parameter"


# ============================================================
# CANDIDATE GENERATION
# ============================================================

def generate_candidates(normalized_data):

    drawing_features = normalized_data[
        "drawing_2d"
    ]["features"]

    drawing_dimensions = normalized_data[
        "drawing_2d"
    ]["dimensions"]

    cad_features = normalized_data[
        "model_3d"
    ]["features"]

    units_verified = are_units_compatible(
        normalized_data
    )

    # Build dimension lookup for each 2D feature.
    dimension_lookup = {
        dimension["dimension_id"]: dimension
        for dimension in drawing_dimensions
    }

    candidates = []
    feature_results = []

    for drawing_feature in drawing_features:

        # Attach lookup internally; it is not written to output.
        drawing_feature["_dimension_lookup"] = (
            dimension_lookup
        )

        feature_candidates = []

        for cad_feature in cad_features:

            type_score = get_type_compatibility(
                drawing_feature,
                cad_feature
            )

            if type_score <= 0:
                continue

            dimension_score, dimension_status = (
                get_dimension_similarity(
                    drawing_feature,
                    cad_feature,
                    units_verified
                )
            )

            # Until dimensional comparison is available,
            # rank only by type compatibility.
            if dimension_score is None:
                combined_score = type_score
                score_basis = "feature_type_only"
            else:
                combined_score = (
                    0.60 * type_score
                    + 0.40 * dimension_score
                )
                score_basis = "feature_type_and_dimension"

            candidate = {
                "drawing_feature_id": drawing_feature[
                    "feature_id"
                ],

                "cad_feature_id": cad_feature[
                    "feature_id"
                ],

                "drawing_feature_type": drawing_feature[
                    "feature_type"
                ],

                "cad_feature_type": cad_feature[
                    "feature_type"
                ],

                "cad_source_face_ids": cad_feature.get(
                    "source_face_ids", []
                ),

                "scores": {
                    "type_compatibility": round(
                        type_score, 4
                    ),
                    "dimension_similarity": (
                        round(dimension_score, 4)
                        if dimension_score is not None
                        else None
                    ),
                    "candidate_score": round(
                        combined_score, 4
                    ),
                    "score_basis": score_basis,
                    "score_type": "heuristic_not_probability"
                },

                "dimension_status": dimension_status,

                "recognition_status": cad_feature.get(
                    "recognition_status",
                    "candidate_requires_validation"
                ),

                "mapping_status": "unverified_candidate"
            }

            feature_candidates.append(candidate)
            candidates.append(candidate)

        feature_candidates.sort(
            key=lambda item: item["scores"]["candidate_score"],
            reverse=True
        )

        feature_results.append({
            "drawing_feature_id": drawing_feature[
                "feature_id"
            ],

            "drawing_feature_type": drawing_feature[
                "feature_type"
            ],

            "description": drawing_feature.get(
                "description"
            ),

            "candidate_count": len(feature_candidates),

            "mapping_status": (
                "candidates_generated"
                if feature_candidates
                else "no_compatible_candidate"
            ),

            "candidates": feature_candidates
        })

        # Remove internal lookup before returning.
        drawing_feature.pop("_dimension_lookup", None)

    return {
        "unit_comparison_enabled": units_verified,
        "total_2d_features": len(drawing_features),
        "total_3d_features": len(cad_features),
        "total_candidate_pairs": len(candidates),
        "features": feature_results,
        "candidate_pairs": candidates
    }


# ============================================================
# MAIN FUNCTION
# ============================================================

def run_candidate_generation(
    input_path,
    output_path
):

    print("\n2D-3D CANDIDATE GENERATION")

    print("[1/3] Loading normalized features...")

    normalized_data = load_json(input_path)

    print("[2/3] Generating candidate correspondences...")

    results = generate_candidates(normalized_data)

    print("[3/3] Saving candidate results...")

    output = {
        "project": "Context_Aware_CAD_Mapping",
        "module": "candidate_generator",
        "status": "completed",
        "method": "rule_based_candidate_generation",
        **results
    }

    save_json(output, output_path)

    print("\nCANDIDATE GENERATION COMPLETED")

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
        results["total_candidate_pairs"]
    )

    print(
        "Dimensional comparison:",
        "ENABLED" if results["unit_comparison_enabled"]
        else "DISABLED - units unverified"
    )

    print("\nCANDIDATE SUMMARY")

    for feature in results["features"]:

        print(
            f"{feature['drawing_feature_id']} | "
            f"{feature['drawing_feature_type']} | "
            f"Candidates: {feature['candidate_count']} | "
            f"Status: {feature['mapping_status']}"
        )

    print("\nSaved output:", output_path)

    return output


# ============================================================
# STANDALONE EXECUTION
# ============================================================

if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    INPUT_JSON = (
        PROJECT_ROOT
        / "outputs"
        / "mapping"
        / "normalized_features.json"
    )

    OUTPUT_JSON = (
        PROJECT_ROOT
        / "outputs"
        / "mapping"
        / "candidate_correspondences.json"
    )

    run_candidate_generation(
        INPUT_JSON,
        OUTPUT_JSON
    )
