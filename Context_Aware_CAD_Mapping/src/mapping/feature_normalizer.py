
"""
Feature Normalizer
------------------
Converts 2D drawing annotations and 3D CAD feature candidates into
a common representation for the future correspondence engine.

Important:
- Original evidence is preserved.
- Drawing dimensions are not automatically assigned to features.
- STEP native units are not assumed to be millimeters.
- Rule scores remain heuristic scores, not probabilities.
"""

import json
import re
from pathlib import Path


# ============================================================
# JSON UTILITIES
# ============================================================

def load_json(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Input JSON not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


# ============================================================
# NUMERIC AND DIMENSION PARSING
# ============================================================

def parse_number(value):
    """
    Handles:
        '12.5'  -> 12.5
        '12,5'  -> 12.5
        'Ø14'   -> 14.0
        'R12,5' -> 12.5
    """

    if value is None:
        return None

    text = str(value).strip()
    text = text.replace("Ø", "").replace("ø", "")
    text = text.replace("R", "").replace("r", "")
    text = text.replace(",", ".")

    match = re.search(r"[-+]?\d*\.?\d+", text)

    if not match:
        return None

    try:
        return float(match.group())
    except ValueError:
        return None


def normalize_dimension(dimension, index, drawing_units):
    raw_value = dimension.get("value")

    return {
        "dimension_id": f"2D_DIM_{index:03d}",
        "type": dimension.get("type", "unknown"),
        "value_raw": raw_value,
        "value_numeric": parse_number(raw_value),
        "unit": drawing_units,
        "view": dimension.get("view"),
        "recognition_confidence": dimension.get("confidence"),
        "source": "2d_drawing",
        "association_status": "unassigned",
        "associated_feature_ids": []
    }


# ============================================================
# 2D FEATURE NORMALIZATION
# ============================================================

def normalize_2d(drawing_data):
    metadata = drawing_data.get("drawing_metadata", {})
    drawing_units = metadata.get("units", "unknown")

    normalized_features = []
    normalized_dimensions = []

    # --------------------------------------------------------
    # Geometric feature annotations
    # --------------------------------------------------------

    for index, feature in enumerate(
        drawing_data.get("geometric_features", []), start=1
    ):

        description = feature.get("description")

        normalized_features.append({
    "feature_id": f"2D_FEATURE_{index:03d}",
    "source": "2d_drawing",

    # Preserve the original drawing annotation identity.
    "source_annotation_id": feature.get("annotation_id"),

    "feature_type": feature.get("type", "unknown"),
    "description": description,
    "view": feature.get("view"),

    "recognition_confidence": feature.get("confidence"),

    # Preserve drawing localization for the visual interface.
    "bounding_box": feature.get("bounding_box"),
    "localization_confidence": feature.get(
        "localization_confidence"
    ),
    "localization_status": feature.get(
        "localization_status",
        "unlocalized"
    ),

    "parameters": {},

    "evidence": {
        "original_annotation": feature,
        "extraction_method": "VLM_annotation"
    },

    "validation_status": (
        "unusable_annotation"
        if not description
        else "unverified_annotation"
    )
})

    # --------------------------------------------------------
    # Dimensions
    # --------------------------------------------------------

    for index, dimension in enumerate(
        drawing_data.get("dimensions", []), start=1
    ):

        normalized_dimensions.append(
            normalize_dimension(
                dimension,
                index,
                drawing_units
            )
        )

    # --------------------------------------------------------
    # Conservative dimension-to-feature association
    # --------------------------------------------------------

    for dimension in normalized_dimensions:

        raw_value = dimension["value_raw"]

        if raw_value is None:
            continue

        numeric_value = dimension["value_numeric"]

        if numeric_value is None:
            continue

        for feature in normalized_features:

            description = feature.get("description")

            if not description:
                continue

            description_number = parse_number(description)

            if description_number is None:
                continue

            if abs(description_number - numeric_value) > 1e-6:
                continue

            # Only associate when dimension type and feature
            # description provide compatible evidence.
            feature_type = feature["feature_type"].lower()
            dimension_type = dimension["type"].lower()
            description_lower = description.lower()

            compatible = (
                (dimension_type == "diameter"
                 and ("hole" in description_lower
                      or "diameter" in description_lower))
                or
                (dimension_type == "radius"
                 and ("radius" in description_lower
                      or "rounded" in description_lower
                      or "fillet" in feature_type))
            )

            if compatible:
                dimension["association_status"] = (
                    "text_value_match_requires_validation"
                )
                dimension["associated_feature_ids"].append(
                    feature["feature_id"]
                )

                feature["parameters"].setdefault(
                    "dimension_references", []
                ).append(dimension["dimension_id"])

    # --------------------------------------------------------
    # Other drawing information
    # --------------------------------------------------------

    return {
        "drawing_metadata": {
            "part_name": metadata.get("part_name"),
            "drawing_units": drawing_units,
            "projection_method": metadata.get("projection_method"),
            "scale": metadata.get("scale")
        },
        "features": normalized_features,
        "dimensions": normalized_dimensions,
        "gdt_annotations": drawing_data.get("gdt_annotations", []),
        "text_annotations": drawing_data.get("text_annotations", []),
        "manufacturing_notes": drawing_data.get(
            "manufacturing_notes", []
        ),
        "uncertainties": drawing_data.get("uncertainties", [])
    }


# ============================================================
# 3D FEATURE NORMALIZATION
# ============================================================

def normalize_3d(semantic_data, slot_data):
    semantic_features = semantic_data.get("features", [])
    slot_features = slot_data.get("features", [])

    source_geometry = semantic_data.get("source_geometry", {})

    step_units = source_geometry.get(
        "coordinate_units",
        "unknown"
    )

    normalized_features = []

    # --------------------------------------------------------
    # Semantic feature candidates
    # --------------------------------------------------------

    for feature in semantic_features:

        parameters = feature.get("parameters", {})
        topology = feature.get("topology", {})

        normalized_features.append({
            "feature_id": feature.get("feature_id"),
            "source": "3d_step",
            "feature_type": feature.get("feature_type", "unknown"),
            "source_face_ids": feature.get("source_face_ids", []),
            "parameters": {
                "radius": parameters.get("radius"),
                "diameter": parameters.get("diameter"),
                "axis_origin": parameters.get("axis_origin"),
                "axis_direction": parameters.get("axis_direction"),
                "angular_coverage_degrees": parameters.get(
                    "angular_coverage_degrees"
                )
            },
            "unit": step_units,
            "topology": topology,
            "recognition_method": "rule_based_semantic_geometry_topology",
            "recognition_score": feature.get("rule_match_score"),
            "score_type": "heuristic_not_probability",
            "recognition_status": feature.get(
                "recognition_status",
                "candidate_requires_validation"
            ),
            "evidence": feature.get("evidence", []),
            "classification_reasons": feature.get(
                "classification_reasons", []
            )
        })

    # --------------------------------------------------------
    # Slot / groove candidates
    # --------------------------------------------------------

    for feature in slot_features:

        parameters = feature.get("parameters", {})

        normalized_features.append({
            "feature_id": feature.get("feature_id"),
            "source": "3d_step",
            "feature_type": feature.get(
                "feature_type",
                "slot_or_groove_candidate"
            ),
            "source_face_ids": feature.get("source_face_ids", []),
            "parameters": {
                "estimated_width": parameters.get("estimated_width"),
                "reference_normal": parameters.get("reference_normal")
            },
            "unit": parameters.get("width_unit", step_units),
            "topology": feature.get("topology", {}),
            "recognition_method": "parallel_planar_faces_and_topology",
            "recognition_score": feature.get("candidate_score"),
            "score_type": "heuristic_not_probability",
            "recognition_status": feature.get(
                "recognition_status",
                "candidate_requires_validation"
            ),
            "evidence": feature.get("geometric_evidence", {}),
            "possible_interpretations": feature.get(
                "possible_interpretations", []
            )
        })

    return {
        "source_geometry": source_geometry,
        "step_units": step_units,
        "features": normalized_features,
        "recognition_notes": semantic_data.get(
            "recognition_notes", []
        )
    }


# ============================================================
# UNIFIED NORMALIZATION
# ============================================================

def normalize_features(
    drawing_path,
    semantic_path,
    slot_path,
    output_path
):

    print("\nFEATURE NORMALIZATION")

    print("[1/3] Loading recognition outputs...")

    drawing_data = load_json(drawing_path)
    semantic_data = load_json(semantic_path)
    slot_data = load_json(slot_path)

    print("[2/3] Normalizing 2D drawing data...")

    normalized_2d = normalize_2d(drawing_data)

    print("[3/3] Normalizing 3D CAD data...")

    normalized_3d = normalize_3d(
        semantic_data,
        slot_data
    )

    output = {
        "project": "Context_Aware_CAD_Mapping",
        "schema_version": "1.0",
        "normalization_status": "completed",

        "unit_compatibility": {
            "drawing_units": normalized_2d[
                "drawing_metadata"
            ]["drawing_units"],
            "step_units": normalized_3d["step_units"],
            "conversion_applied": False,
            "status": "unverified",
            "note": (
                "Do not compare dimensions until STEP units "
                "are verified."
            )
        },

        "drawing_2d": normalized_2d,
        "model_3d": normalized_3d,

        "normalization_notes": [
            "Original recognition evidence is preserved.",
            "2D dimension associations are provisional.",
            "3D recognition scores are heuristic scores.",
            "STEP native units have not been converted.",
            "No 2D-to-3D correspondence has been established yet."
        ]
    }

    save_json(output, output_path)

    print("\nNORMALIZATION COMPLETED")

    print(
        "2D features:",
        len(normalized_2d["features"])
    )

    print(
        "2D dimensions:",
        len(normalized_2d["dimensions"])
    )

    print(
        "3D feature candidates:",
        len(normalized_3d["features"])
    )

    print("\nSaved output:", output_path)

    return output


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    DRAWING_JSON = (
        PROJECT_ROOT / "outputs" / "2d" / "2d_annotations.json"
    )

    SEMANTIC_JSON = (
        PROJECT_ROOT / "outputs" / "3d" / "semantic_features.json"
    )

    SLOT_JSON = (
        PROJECT_ROOT / "outputs" / "3d" / "slot_candidates.json"
    )

    OUTPUT_JSON = (
        PROJECT_ROOT / "outputs" / "mapping" /
        "normalized_features.json"
    )

    normalize_features(
        DRAWING_JSON,
        SEMANTIC_JSON,
        SLOT_JSON,
        OUTPUT_JSON
    )
